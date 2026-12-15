"""
Data I/O and parsers for Caves3D:
- Garmin MapSource / BaseCamp (.gdb) waypoints
- Google Earth / Therion (.kml / .kmz) entrance points and 3D survey centerlines
- Excel (.xlsx, .xls, .csv) and clipboard TSV paste
- Local JSON project database (data/caves_db.json)
"""

import os
import re
import json
import struct
import zipfile
import xml.etree.ElementTree as ET


CAVE_PALETTE = [
    "#00838F", "#D97706", "#C2185B", "#2E7D32",
    "#1565C0", "#6A1B9A", "#D84315", "#00695C",
    "#AD1457", "#283593", "#558B2F", "#EF6C00",
    "#4527A0", "#0277BD", "#8E24AA", "#B71C1C",
]

SPRING_KEYWORDS = (
    "выныр", "источ", "родник", "дренаж", "руч", "вод", "сифон", "разгруз", "ключ", "воклюз"
)
PONOR_KEYWORDS = ("понор", "поглощ")

POINT_TYPE_LABELS = {
    "cave": "Пещера",
    "ponor": "Понор",
    "spring": "Выход воды",
    "arch": "Арка",
    "grotto": "Грот",
    "sinkhole": "Воронка",
    "unknown": "Неизвестно",
}


def is_spring_name(name: str) -> bool:
    s = (name or "").lower()
    return any(kw in s for kw in SPRING_KEYWORDS)


def is_ponor_name(name: str) -> bool:
    s = (name or "").lower()
    return any(kw in s for kw in PONOR_KEYWORDS)


def parse_point_type(raw: str, fallback_name: str = "") -> str:
    """Normalize Russian/English object type strings into 'cave', 'ponor', 'spring', 'arch', 'grotto', or 'unknown'."""
    t = (raw or "").strip().lower()
    if t:
        if "понор" in t or "ponor" in t or "поглощ" in t:
            return "ponor"
        if any(k in t for k in ("выход", "источ", "родник", "выныр", "дренаж", "разгруз", "воклюз", "spring", "outlet")):
            return "spring"
        if "арк" in t or "arch" in t:
            return "arch"
        if "грот" in t or "grotto" in t:
            return "grotto"
        if "ворон" in t or "sinkhole" in t:
            return "sinkhole"
        if "неизв" in t or "unknown" in t or t == "?":
            return "unknown"
        if "пещер" in t or "cave" in t:
            return "cave"
    if fallback_name:
        if is_ponor_name(fallback_name):
            return "ponor"
        if is_spring_name(fallback_name):
            return "spring"
    return "cave"


def is_ponor_point(obj: dict) -> bool:
    return obj.get("point_type") == "ponor"


def is_spring_point(obj: dict) -> bool:
    ptype = obj.get("point_type")
    if ptype == "spring" or (not ptype and obj.get("is_spring")):
        return True
    if ptype in ("cave", "ponor", "arch", "grotto", "sinkhole", "unknown"):
        return False
    return is_spring_name(obj.get("name", ""))


def is_hydro_point(obj: dict) -> bool:
    """True for ponors and water outlets (excluded from the main Caves table/list)."""
    return is_ponor_point(obj) or is_spring_point(obj)


def pick_cave_color(index: int) -> str:
    return CAVE_PALETTE[index % len(CAVE_PALETTE)]


def _clean_str(val) -> str:
    """Return clean string, converting None / NaN / dash placeholders to empty string."""
    if val is None:
        return ""
    if isinstance(val, float) and val != val:
        return ""
    s = str(val).strip()
    if s.lower() in ("nan", "none", "null", "—", "-"):
        return ""
    return s


def resolve_marker_color(cave: dict, fallback_idx: int = 0) -> str:
    """
    Determine symbol color for map & list:
    - Ponors and water outlets (springs): always blue (#0091ea)
    - Caves/unknown:
      - 'искать' -> bright red (#ff1744)
      - 'проверять' -> bright green (#00c853)
      - 'пусто' -> gray (#6e7781)
      - empty note -> black (#111111)
      - other note -> base cave color
    """
    if is_hydro_point(cave):
        return "#0091ea"
    note = (cave.get("note") or "").strip().lower()
    if not note:
        return "#111111"
    if "искать" in note:
        return "#ff1744"
    if "провер" in note:
        return "#00c853"
    if "пусто" in note:
        return "#6e7781"
    return cave.get("color") or pick_cave_color(fallback_idx)


def parse_float(val, default=None):
    """Parse float accepting comma decimal separators and units like '2330 м'."""
    if val is None:
        return default
    if isinstance(val, (int, float)):
        if val != val:  # NaN
            return default
        return float(val)
    s = str(val).strip().replace(",", ".")
    if not s or s in ("-", "—", "н/д", "none", "nan"):
        return default
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else default


def parse_coord(val):
    """Parse decimal degrees (43.7995 / 43,7995) or DMS/DM strings."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        if val != val:
            return None
        return float(val)
    s = str(val).strip().replace(",", ".")
    if not s:
        return None
    # Direct decimal
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", s):
        return float(s)
    # DMS / DM like 43°47'58.2" or 43 47.970
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    if len(nums) >= 2:
        deg = float(nums[0])
        mins = float(nums[1])
        secs = float(nums[2]) if len(nums) >= 3 else 0.0
        res = deg + mins / 60.0 + secs / 3600.0
        if any(ch in s.upper() for ch in ("S", "W", "-")):
            res = -res
        return round(res, 6)
    return parse_float(s)


def parse_garmin_gdb(filepath: str) -> list[dict]:
    """Parse waypoints from binary Garmin MapSource (.gdb) files."""
    with open(filepath, "rb") as f:
        data = f.read()

    pattern = b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\xff\xff\xff\xff"
    pos = 0
    caves = []

    while True:
        idx = data.find(pattern, pos)
        if idx == -1:
            break
        coords_offset = idx + len(pattern)
        if coords_offset + 8 <= len(data):
            lat_sc, lon_sc = struct.unpack("<ii", data[coords_offset:coords_offset + 8])
            lat = lat_sc * 180.0 / (2 ** 31)
            lon = lon_sc * 180.0 / (2 ** 31)

            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 and (abs(lat) > 0.01 or abs(lon) > 0.01):
                chunk = data[max(0, idx - 60):idx]
                stripped = chunk.rstrip(b"\x00")
                last_null = stripped.rfind(b"\x00")
                raw_name = stripped[last_null + 1:] if last_null != -1 else stripped
                name = ""
                for enc in ("utf-8", "windows-1251", "cp866", "latin1"):
                    try:
                        name = raw_name.decode(enc)
                        break
                    except UnicodeDecodeError:
                        pass

                if name.startswith("W") and len(name) > 1:
                    name = name[1:]
                clean_name = "".join(c for c in name if c.isprintable()).strip()
                if not clean_name:
                    clean_name = f"Точка {len(caves) + 1}"

                ptype = "spring" if is_spring_name(clean_name) else "cave"
                caves.append({
                    "id": f"gdb_{len(caves) + 1}_{abs(hash(clean_name)) % 10000}",
                    "name": clean_name,
                    "point_type": ptype,
                    "admin_only": (ptype == "spring"),
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "altitude": None,
                    "length": None,
                    "depth": None,
                    "has_survey": False,
                    "survey_file": "",
                    "survey_segments": [],
                    "photo": "",
                    "note": "",
                    "color": pick_cave_color(len(caves)),
                })
        pos = idx + 1

    return caves


def _local_tag(elem) -> str:
    return elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag


def _read_kml_root(filepath: str):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".kmz":
        with zipfile.ZipFile(filepath, "r") as z:
            kml_files = [n for n in z.namelist() if n.lower().endswith(".kml")]
            if not kml_files:
                return None
            xml_bytes = z.read(kml_files[0])
    else:
        with open(filepath, "rb") as f:
            xml_bytes = f.read()

    try:
        return ET.fromstring(xml_bytes)
    except ET.ParseError:
        text = xml_bytes.decode("utf-8", errors="replace")
        text = re.sub(r"<\?xml[^>]*\?>", '<?xml version="1.0" encoding="utf-8"?>', text, count=1)
        return ET.fromstring(text.encode("utf-8"))


def _parse_coord_tokens(text: str) -> list[tuple[float, float, float | None]]:
    pts = []
    if not text:
        return pts
    for tok in text.replace("\t", " ").replace("\n", " ").split():
        parts = tok.split(",")
        if len(parts) >= 2:
            try:
                lon = float(parts[0])
                lat = float(parts[1])
                z = float(parts[2]) if len(parts) >= 3 and parts[2] != "" else None
                pts.append((lon, lat, z))
            except ValueError:
                continue
    return pts


def _calc_3d_length_and_amp(segments: list[list[tuple[float, float, float | None]]]):
    """Estimate 3D polyline length (m) and vertical amplitude (m) from lon/lat/z segments."""
    import math
    total_len = 0.0
    zs = []
    for seg in segments:
        for i, (lon, lat, z) in enumerate(seg):
            if z is not None:
                zs.append(z)
            if i > 0:
                lon0, lat0, z0 = seg[i - 1]
                dx = (lon - lon0) * 111320.0 * math.cos(math.radians((lat + lat0) * 0.5))
                dy = (lat - lat0) * 110574.0
                dz = (z - z0) if (z is not None and z0 is not None) else 0.0
                total_len += math.sqrt(dx * dx + dy * dy + dz * dz)
    amp = (max(zs) - min(zs)) if len(zs) >= 2 else None
    z_max = max(zs) if zs else None
    return (round(total_len, 1) if total_len > 0 else None,
            round(amp, 1) if amp is not None else None,
            round(z_max, 1) if z_max is not None else None)


def parse_kml_or_kmz(filepath: str) -> list[dict]:
    """
    Parse caves from KML/KMZ.
    - If file contains <Point> placemarks (catalog of entrances), extracts each point.
    - If file contains 3D <LineString> polylines (e.g., Therion/Compass cave survey),
      extracts survey segments, computes length/amplitude, and returns entrance(s).
    """
    root = _read_kml_root(filepath)
    if root is None:
        return []

    placemarks = [e for e in root.iter() if _local_tag(e) == "Placemark"]
    point_caves = []
    line_segments = []
    first_line_name = ""

    for pm in placemarks:
        pm_name = ""
        pm_desc = ""
        for ch in pm:
            t = _local_tag(ch)
            if t == "name" and ch.text:
                pm_name = ch.text.strip()
            elif t == "description" and ch.text:
                pm_desc = ch.text.strip()

        # Check Points
        for pt in pm.iter():
            if _local_tag(pt) == "Point":
                for c_el in pt:
                    if _local_tag(c_el) == "coordinates" and c_el.text:
                        coords = _parse_coord_tokens(c_el.text)
                        if coords:
                            lon, lat, z = coords[0]
                            name = pm_name or f"Точка {len(point_caves) + 1}"
                            l_val, d_val = _extract_ld_from_desc(pm_desc)
                            ptype = "spring" if is_spring_name(name) else "cave"
                            point_caves.append({
                                "id": f"kml_{len(point_caves) + 1}_{abs(hash(name)) % 10000}",
                                "name": name,
                                "point_type": ptype,
                                "admin_only": (ptype == "spring"),
                                "lat": round(lat, 6),
                                "lon": round(lon, 6),
                                "altitude": round(z, 1) if z is not None else None,
                                "length": l_val,
                                "depth": d_val,
                                "has_survey": False,
                                "survey_file": "",
                                "survey_segments": [],
                                "photo": "",
                                "note": "",
                                "color": pick_cave_color(len(point_caves)),
                            })

        # Check LineStrings (3D survey centerlines)
        for ls in pm.iter():
            if _local_tag(ls) == "LineString":
                for c_el in ls:
                    if _local_tag(c_el) == "coordinates" and c_el.text:
                        pts = _parse_coord_tokens(c_el.text)
                        if len(pts) >= 2:
                            line_segments.append(pts)
                            if not first_line_name and pm_name:
                                first_line_name = pm_name

    # If file is primarily a 3D survey (has LineStrings and <= 1 Point)
    if line_segments and len(point_caves) <= 1:
        calc_len, calc_amp, calc_zmax = _calc_3d_length_and_amp(line_segments)
        base_name = os.path.splitext(os.path.basename(filepath))[0]
        if point_caves:
            cave = point_caves[0]
            cave["has_survey"] = True
            cave["survey_file"] = os.path.basename(filepath)
            cave["survey_segments"] = line_segments
            if cave["length"] is None:
                cave["length"] = calc_len
            if cave["depth"] is None:
                cave["depth"] = calc_amp
            if cave["altitude"] is None:
                cave["altitude"] = calc_zmax
            return [cave]

        lon0, lat0, z0 = line_segments[0][0]
        return [{
            "id": f"survey_{abs(hash(base_name)) % 100000}",
            "name": first_line_name or base_name,
            "lat": round(lat0, 6),
            "lon": round(lon0, 6),
            "altitude": round(z0, 1) if z0 is not None else calc_zmax,
            "length": calc_len,
            "depth": calc_amp,
            "has_survey": True,
            "survey_file": os.path.basename(filepath),
            "survey_segments": line_segments,
            "photo": "",
            "color": pick_cave_color(0),
        }]

    return point_caves


def parse_survey_only_kml(filepath: str) -> dict | None:
    """Parse a 3D survey KML/KMZ to attach onto an existing cave row."""
    root = _read_kml_root(filepath)
    if root is None:
        return None
    segments = []
    for elem in root.iter():
        if _local_tag(elem) == "LineString":
            for ch in elem:
                if _local_tag(ch) == "coordinates" and ch.text:
                    pts = _parse_coord_tokens(ch.text)
                    if len(pts) >= 2:
                        segments.append(pts)
    if not segments:
        return None
    calc_len, calc_amp, calc_zmax = _calc_3d_length_and_amp(segments)
    return {
        "survey_file": os.path.basename(filepath),
        "survey_segments": segments,
        "length": calc_len,
        "depth": calc_amp,
        "altitude": calc_zmax,
    }


def parse_lox_file(filepath: str) -> dict | None:
    """
    Parse Therion Loch (.lox) binary 3D cave model.
    Extracts stations (x, y, z), underground shots, and 3D passage wall scraps (pts + tris).
    Detects whether coordinates are UTM (e.g. UTM 37N for Dzentu) or local meters.
    """
    import math
    if not os.path.exists(filepath):
        return None

    with open(filepath, "rb") as f:
        data = f.read()

    pos = 0
    stations = {}
    station_order = []
    shots = []
    scraps = []

    while pos + 16 <= len(data):
        ctype, rec_bytes, n_rec, str_bytes = struct.unpack_from("<4I", data, pos)
        rec_start = pos + 16
        str_start = rec_start + rec_bytes
        if str_start + str_bytes > len(data):
            break

        if ctype == 2 and n_rec > 0:
            per = rec_bytes // n_rec
            if per >= 52:
                for k in range(n_rec):
                    off = rec_start + k * per
                    u = struct.unpack_from("<7I", data, off)
                    x, y, z = struct.unpack_from("<3d", data, off + 28)
                    st_id, flags = u[0], u[6]
                    stations[st_id] = (x, y, z, flags)
                    station_order.append(st_id)
        elif ctype == 3 and n_rec > 0:
            per = rec_bytes // n_rec
            if per >= 76:
                for k in range(n_rec):
                    off = rec_start + k * per
                    f_id, t_id = struct.unpack_from("<2I", data, off)
                    s_flags = struct.unpack_from("<I", data, off + 72)[0]
                    shots.append((f_id, t_id, s_flags))
        elif ctype == 4 and n_rec > 0:
            per = rec_bytes // n_rec
            if per >= 32:
                for k in range(n_rec):
                    u = struct.unpack_from("<8I", data, rec_start + k * per)
                    n_pts, pts_pos, _, n_tri, tri_pos, _ = u[2], u[3], u[4], u[5], u[6], u[7]
                    if n_pts > 0 and n_tri > 0:
                        pts = [
                            struct.unpack_from("<3d", data, str_start + pts_pos + i * 24)
                            for i in range(n_pts)
                        ]
                        tris = [
                            struct.unpack_from("<3I", data, str_start + tri_pos + i * 12)
                            for i in range(n_tri)
                        ]
                        scraps.append((pts, tris))

        pos = str_start + str_bytes

    if not stations:
        return None

    # Compute total 3D length from main underground centerline shots
    # Skip surface (1), duplicate (2), and splay/wall shots (8, 16)
    total_len = 0.0
    ug_edges = []
    for f_id, t_id, s_flags in shots:
        if s_flags & (1 | 2 | 8 | 16):
            continue
        if f_id in stations and t_id in stations:
            x0, y0, z0, _ = stations[f_id]
            x1, y1, z1, _ = stations[t_id]
            total_len += math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
            ug_edges.append(((x0, y0, z0), (x1, y1, z1)))

    zs = [v[2] for v in stations.values()]
    amp = (max(zs) - min(zs)) if len(zs) >= 2 else None

    # Reference station (entrance flag & 2 if present, else highest/first station)
    ent_ids = [sid for sid in station_order if stations[sid][3] & 2]
    if ent_ids:
        ref_id = ent_ids[0]
    else:
        # Prefer station (0,0,0) if present, else highest underground station
        zero_ids = [sid for sid in station_order if abs(stations[sid][0]) < 1e-6 and abs(stations[sid][1]) < 1e-6]
        ref_id = zero_ids[0] if zero_ids else max(station_order, key=lambda sid: stations[sid][2])
    ref_xyz = stations[ref_id][:3]

    xs = [v[0] for v in stations.values()]
    ys = [v[1] for v in stations.values()]
    avg_x = sum(xs) / len(xs)
    avg_y = sum(ys) / len(ys)
    is_utm = (100000.0 <= avg_x <= 900000.0 and 4000000.0 <= avg_y <= 6000000.0)

    lon_ref, lat_ref, alt_ref = None, None, None
    if is_utm:
        try:
            from rasterio.warp import transform
            # Dzentu lies near the 42E meridian between UTM 37N (EPSG:32637) and UTM 38N (EPSG:32638)
            epsg = "EPSG:32637" if avg_x >= 250000.0 else "EPSG:32638"
            lons, lats = transform(epsg, "EPSG:4326", [ref_xyz[0]], [ref_xyz[1]])
            lon_ref, lat_ref = round(float(lons[0]), 6), round(float(lats[0]), 6)
            alt_ref = round(float(ref_xyz[2]), 1)
        except Exception:
            is_utm = False

    return {
        "stations": stations,
        "edges": ug_edges,
        "scraps": scraps,
        "ref_xyz": ref_xyz,
        "is_utm": is_utm,
        "lon": lon_ref,
        "lat": lat_ref,
        "altitude": alt_ref,
        "length": round(total_len, 1) if total_len > 0 else None,
        "depth": round(amp, 1) if amp is not None else None,
    }


def parse_survey_only_file(filepath: str) -> dict | None:
    """Parse a 3D survey (.lox, .kml, or .kmz) to attach onto an existing cave."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".lox":
        parsed = parse_lox_file(filepath)
        if not parsed:
            return None
        return {
            "survey_file": filepath,
            "survey_segments": [],
            "length": parsed.get("length"),
            "depth": parsed.get("depth"),
            "altitude": parsed.get("altitude"),
            "lon": parsed.get("lon"),
            "lat": parsed.get("lat"),
        }
    return parse_survey_only_kml(filepath)


def _extract_ld_from_desc(desc: str):
    if not desc:
        return None, None
    m = re.search(r"(?:l/a\s*[:=]?\s*)?(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", desc, re.I)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None, None


def _map_columns(headers: list[str]) -> dict[str, int]:
    """Detect column indices by Russian/English header names."""
    mapping = {}
    for idx, raw_h in enumerate(headers):
        h = str(raw_h or "").strip().lower()
        if not h:
            continue
        if "name" not in mapping and any(k in h for k in ("назв", "имя", "пещер", "объект", "name", "title")):
            mapping["name"] = idx
        elif "lat" not in mapping and any(k in h for k in ("широт", "lat", "с.ш")):
            mapping["lat"] = idx
        elif "lon" not in mapping and any(k in h for k in ("долгот", "lon", "lng", "в.д")):
            mapping["lon"] = idx
        elif "altitude" not in mapping and (h == "z" or any(k in h for k in ("высот", "отмет", "абс", "alt", "ele"))):
            mapping["altitude"] = idx
        elif "length" not in mapping and any(k in h for k in ("длин", "протяж", "length", "len")):
            mapping["length"] = idx
        elif "depth" not in mapping and any(k in h for k in ("амплит", "глубин", "depth", "amp")):
            mapping["depth"] = idx
        elif "survey_image" not in mapping and any(k in h for k in ("план", "разрез", "схем", "survey_image", "plan")):
            mapping["survey_image"] = idx
        elif "survey" not in mapping and any(k in h for k in ("топо", "съем", "съём", "survey")):
            mapping["survey"] = idx
        elif "photo" not in mapping and any(k in h for k in ("фото", "photo", "img")):
            mapping["photo"] = idx
        elif "description" not in mapping and any(k in h for k in ("описан", "кадастр", "desc", "text")):
            mapping["description"] = idx
        elif any(k in h for k in ("что додел", "статус", "missing", "status")):
            continue
        elif "note" not in mapping and any(k in h for k in ("примеч", "замет", "note")):
            mapping["note"] = idx
        elif "point_type" not in mapping and any(k in h for k in ("тип", "type")):
            mapping["point_type"] = idx
        elif "admin_only" not in mapping and any(k in h for k in ("админ", "admin", "скры")):
            mapping["admin_only"] = idx
    return mapping


def _rows_to_caves(rows: list[list]) -> list[dict]:
    """Convert raw 2D table rows (header optional) into normalized cave dicts."""
    clean_rows = [r for r in rows if any(str(c or "").strip() for c in r)]
    if not clean_rows:
        return []

    first = [str(c or "").strip() for c in clean_rows[0]]
    col_map = _map_columns(first)

    has_header = len(col_map) >= 2
    data_rows = clean_rows[1:] if has_header else clean_rows
    if not has_header:
        # Positional fallback: Name, Lat, Lon, Alt, Length, Depth, Survey
        col_map = {
            "name": 0,
            "lat": 1,
            "lon": 2,
            "altitude": 3,
            "length": 4,
            "depth": 5,
            "survey": 6,
        }

    caves = []
    for r in data_rows:
        def cell(key):
            i = col_map.get(key)
            return r[i] if (i is not None and i < len(r)) else None

        name = str(cell("name") or "").strip()
        lat = parse_coord(cell("lat"))
        lon = parse_coord(cell("lon"))
        if not name and lat is None and lon is None:
            continue
        if not name:
            name = f"Пещера {len(caves) + 1}"

        alt = parse_float(cell("altitude"))
        length = parse_float(cell("length"))
        depth = parse_float(cell("depth"))

        surv_raw = _clean_str(cell("survey"))
        surv_low = surv_raw.lower()
        has_survey = surv_low in ("1", "да", "yes", "true", "+", "есть", "есть в проекте") or surv_low.startswith("есть")
        survey_file = ""
        m_surv = re.search(r"([^\s()]+?\.(?:lox|kmz|kml))", surv_raw, re.I)
        if m_surv:
            survey_file = m_surv.group(1) if "/" in surv_raw or "\\" in surv_raw else surv_raw
            if "(" in surv_raw and ")" in surv_raw:
                survey_file = m_surv.group(1)
            has_survey = True
        elif surv_low.endswith((".kml", ".kmz", ".lox")):
            survey_file = surv_raw
            has_survey = True

        survey_image = _clean_str(cell("survey_image"))
        photo = _clean_str(cell("photo"))
        description = _clean_str(cell("description"))
        note = _clean_str(cell("note"))

        type_raw = str(cell("point_type") or "").strip()
        ptype = parse_point_type(type_raw, fallback_name=name)

        adm_raw = str(cell("admin_only") or "").strip().lower()
        if adm_raw in ("1", "да", "yes", "true", "+", "скрыто", "только админ"):
            adm_only = True
        elif adm_raw in ("0", "нет", "no", "false", "видно всем"):
            adm_only = False
        else:
            adm_only = (ptype == "spring")

        caves.append({
            "id": f"tbl_{len(caves) + 1}_{abs(hash(name)) % 10000}",
            "name": name,
            "point_type": ptype,
            "admin_only": adm_only,
            "lat": round(lat, 6) if lat is not None else None,
            "lon": round(lon, 6) if lon is not None else None,
            "altitude": round(alt, 1) if alt is not None else None,
            "length": round(length, 1) if length is not None else None,
            "depth": round(depth, 1) if depth is not None else None,
            "has_survey": has_survey,
            "survey_file": survey_file,
            "survey_image": survey_image,
            "survey_segments": [],
            "photo": photo,
            "description": description,
            "note": note,
            "color": pick_cave_color(len(caves)),
        })

    return caves


def parse_excel_file(filepath: str) -> list[dict]:
    """Read caves table from .xlsx, .xlsm, .xls, or .csv (all worksheets for Excel)."""
    import pandas as pd
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(filepath, sep=None, engine="python")
        headers = [str(c) for c in df.columns]
        rows = [headers] + df.where(df.notna(), None).values.tolist()
        return _rows_to_caves(rows)

    sheets = pd.read_excel(filepath, sheet_name=None)
    all_caves = []
    for df in sheets.values():
        if df is None or df.empty:
            continue
        headers = [str(c) for c in df.columns]
        rows = [headers] + df.where(df.notna(), None).values.tolist()
        all_caves.extend(_rows_to_caves(rows))
    return all_caves


def parse_clipboard_tsv(text: str) -> list[dict]:
    """Parse rows copied directly from Excel (tab- or semicolon-separated)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    sep = "\t" if "\t" in lines[0] else ";"
    rows = [[cell.strip() for cell in ln.split(sep)] for ln in lines]
    return _rows_to_caves(rows)


def merge_caves(existing: list[dict], incoming: list[dict]) -> tuple[list[dict], int, int]:
    """
    Merge incoming caves into existing list by normalized name.
    Updates non-empty fields on matched names; appends new caves.
    Returns (merged_list, updated_count, added_count).
    """
    merged = [dict(c) for c in existing]
    by_name = {c["name"].strip().lower(): i for i, c in enumerate(merged) if c.get("name")}
    updated = 0
    added = 0

    for inc in incoming:
        key = (inc.get("name") or "").strip().lower()
        if key and key in by_name:
            target = merged[by_name[key]]
            for field in ("lat", "lon", "altitude", "length", "depth"):
                if inc.get(field) is not None:
                    target[field] = inc[field]
            if inc.get("has_survey"):
                target["has_survey"] = True
            if inc.get("survey_file"):
                target["survey_file"] = inc["survey_file"]
            if inc.get("survey_segments"):
                target["survey_segments"] = inc["survey_segments"]
            if inc.get("survey_image"):
                target["survey_image"] = inc["survey_image"]
            if inc.get("photo"):
                target["photo"] = inc["photo"]
            if inc.get("description"):
                target["description"] = inc["description"]
            if inc.get("note"):
                target["note"] = inc["note"]
            if inc.get("point_type") in POINT_TYPE_LABELS:
                target["point_type"] = inc["point_type"]
            if "admin_only" in inc:
                target["admin_only"] = bool(inc["admin_only"])
            updated += 1
        else:
            new_cave = dict(inc)
            if not new_cave.get("color"):
                new_cave["color"] = pick_cave_color(len(merged))
            merged.append(new_cave)
            if key:
                by_name[key] = len(merged) - 1
            added += 1

    return merged, updated, added


def sync_from_catalog_excel(existing: list[dict], catalog_path: str) -> tuple[list[dict], int, int]:
    """
    Synchronize caves database from an externally edited caves_catalog.xlsx.
    Preserves internal IDs, colors, KML segments, and relative survey/photo paths while
    applying all edits (including clearing fields, changing point_type, adding/removing rows).
    Returns (synced_caves, updated_count, added_count).
    """
    incoming = parse_excel_file(catalog_path)
    if not incoming:
        return list(existing), 0, 0

    by_name = {
        (c.get("name") or "").strip().lower(): dict(c)
        for c in existing
        if (c.get("name") or "").strip()
    }

    synced = []
    updated = 0
    added = 0
    seen_ids = set()

    for idx, inc in enumerate(incoming):
        key = (inc.get("name") or "").strip().lower()
        old = by_name.get(key)
        if old is not None:
            merged_obj = dict(old)
            for field in ("name", "lat", "lon", "altitude", "length", "depth", "description", "note"):
                merged_obj[field] = inc.get(field)
            merged_obj["point_type"] = inc.get("point_type") or old.get("point_type") or "cave"
            merged_obj["admin_only"] = bool(inc.get("admin_only", merged_obj["point_type"] == "spring"))

            inc_surv = (inc.get("survey_file") or "").strip()
            old_surv = (old.get("survey_file") or "").strip()
            merged_obj["has_survey"] = bool(inc.get("has_survey", False))
            if inc_surv:
                if old_surv and os.path.basename(old_surv).lower() == os.path.basename(inc_surv).lower():
                    merged_obj["survey_file"] = old_surv
                else:
                    merged_obj["survey_file"] = inc_surv
            elif merged_obj["has_survey"] and old_surv:
                merged_obj["survey_file"] = old_surv
            else:
                merged_obj["survey_file"] = ""
            if not merged_obj["has_survey"]:
                merged_obj["survey_segments"] = []

            inc_simg = (inc.get("survey_image") or "").strip()
            old_simg = (old.get("survey_image") or "").strip()
            if inc_simg:
                if old_simg and os.path.basename(old_simg).lower() == os.path.basename(inc_simg).lower():
                    merged_obj["survey_image"] = old_simg
                else:
                    merged_obj["survey_image"] = inc_simg
            else:
                merged_obj["survey_image"] = ""

            inc_photo = (inc.get("photo") or "").strip()
            old_photo = (old.get("photo") or "").strip()
            if inc_photo:
                if old_photo and os.path.basename(old_photo).lower() == os.path.basename(inc_photo).lower():
                    merged_obj["photo"] = old_photo
                else:
                    merged_obj["photo"] = inc_photo
            else:
                merged_obj["photo"] = ""

            if any(
                merged_obj.get(k) != old.get(k)
                for k in ("name", "point_type", "admin_only", "lat", "lon", "altitude",
                          "length", "depth", "description", "note", "has_survey", "survey_file", "survey_image", "photo")
            ):
                updated += 1
            obj = merged_obj
        else:
            obj = dict(inc)
            if not obj.get("color"):
                obj["color"] = pick_cave_color(idx)
            added += 1

        cid = obj.get("id") or f"tbl_{idx + 1}_{abs(hash(obj.get('name', ''))) % 10000}"
        while cid in seen_ids:
            cid = f"{cid}_{idx + 1}"
        obj["id"] = cid
        seen_ids.add(cid)
        synced.append(obj)

    return synced, updated, added


def load_caves_db(json_path: str) -> list[dict] | None:
    if not os.path.exists(json_path):
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        return None
    for idx, c in enumerate(data):
        if not c.get("id"):
            c["id"] = f"cave_{idx + 1}"
        if not c.get("color"):
            c["color"] = pick_cave_color(idx)
        if not c.get("point_type"):
            c["point_type"] = "spring" if is_spring_name(c.get("name", "")) else "cave"
        if "admin_only" not in c:
            c["admin_only"] = (c["point_type"] == "spring")
        if "note" not in c:
            c["note"] = ""
        else:
            c["note"] = _clean_str(c["note"])
        if "description" not in c:
            c["description"] = ""
        else:
            c["description"] = _clean_str(c["description"])
        c["photo"] = _clean_str(c.get("photo"))
        c["survey_file"] = _clean_str(c.get("survey_file"))
        c["survey_image"] = _clean_str(c.get("survey_image"))
    return data


def remove_waypoints_from_gdb(gdb_path: str, names_to_remove: set[str]) -> int:
    """
    Safely remove matching waypoint ('W') records from a Garmin MapSource .gdb file
    while preserving tracks ('T'), map sets ('L'), and trailer ('V') records intact.
    Creates a .bak backup before first modification. Returns number of removed waypoints.
    """
    if not names_to_remove or not os.path.exists(gdb_path):
        return 0
    targets = {n.strip().lower() for n in names_to_remove if n and n.strip()}
    if not targets:
        return 0

    with open(gdb_path, "rb") as f:
        raw = f.read()

    if not raw.startswith(b"MsRcf\x00"):
        raise ValueError("Файл не является корректным Garmin .gdb (MsRcf)")

    marker = b"MapSource\x00"
    m_pos = raw.find(marker)
    if m_pos == -1 or m_pos > 128:
        raise ValueError("Неизвестный заголовок Garmin .gdb")
    pos = m_pos + len(marker)
    header = raw[:pos]

    kept_chunks = [header]
    removed = 0
    while pos + 5 <= len(raw):
        rlen, rtype = struct.unpack("<IB", raw[pos:pos + 5])
        end = pos + 5 + rlen
        if end > len(raw):
            raise ValueError(f"Повреждённая структура записей .gdb на смещении {pos}")
        rec_bytes = raw[pos:end]
        if rtype == ord("W"):
            payload = raw[pos + 5:end]
            raw_name = payload.split(b"\x00", 1)[0]
            wname = ""
            for enc in ("utf-8", "windows-1251", "cp866", "latin1"):
                try:
                    wname = raw_name.decode(enc).strip().lower()
                    break
                except UnicodeDecodeError:
                    pass
            if wname in targets:
                removed += 1
                pos = end
                continue
        kept_chunks.append(rec_bytes)
        pos = end

    if pos != len(raw):
        raise ValueError("Неполное чтение файла .gdb")

    if removed > 0:
        bak_path = gdb_path + ".bak"
        if not os.path.exists(bak_path):
            with open(bak_path, "wb") as bf:
                bf.write(raw)
        tmp_path = gdb_path + ".tmp"
        with open(tmp_path, "wb") as tf:
            tf.write(b"".join(kept_chunks))
        os.replace(tmp_path, gdb_path)

    return removed


def compute_cave_status(cave: dict, base_dir: str = "") -> tuple[str, str]:
    """
    Compute readiness status and a concise list of what is missing.
    Returns (status_label, missing_summary).
    """
    missing = []
    if cave.get("lat") is None or cave.get("lon") is None:
        missing.append("координаты")

    if is_spring_point(cave) or is_ponor_point(cave) or cave.get("point_type") in ("arch", "grotto"):
        if not (cave.get("description") or cave.get("note")):
            missing.append("описание/заметка")
        if not missing:
            return "Готово", "—"
        return "Частично", ", ".join(missing)

    if cave.get("point_type") == "unknown":
        missing.append("уточнить тип")
        if not (cave.get("description") or cave.get("note")):
            missing.append("описание/заметка")
        if len(missing) >= 3:
            return "Нет данных", ", ".join(missing)
        return "Частично", ", ".join(missing)

    if cave.get("length") is None and cave.get("depth") is None:
        missing.append("длина/глубина")
    desc = (cave.get("description") or "").strip()
    if not desc:
        missing.append("описание")
    photo = (cave.get("photo") or "").strip()
    if not photo:
        missing.append("фото")

    if not missing:
        return "Готово", "—"
    if len(missing) >= 3:
        return "Нет данных", ", ".join(missing)
    return "Частично", ", ".join(missing)


def _write_catalog_sheet(ws, items: list[dict], base_dir: str = ""):
    """Populate a single Excel catalog worksheet with formatting and type dropdown."""
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    headers = [
        "№", "Название", "Тип", "Широта", "Долгота", "Высота (м)",
        "Длина (м)", "Амплитуда (м)", "Краткое описание",
        "Топосъёмка", "План / разрез", "Фото", "Статус", "Что доделать", "Примечание", "Только админ",
    ]
    ws.append(headers)

    hdr_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    hdr_font = Font(name="Segoe UI", size=10, bold=True)
    thin = Side(border_style="thin", color="D0D7DE")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for col_i in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_i)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.border = border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 24

    status_fills = {
        "Готово": PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid"),
        "Частично": PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid"),
        "Нет данных": PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid"),
    }

    for idx, c in enumerate(items, start=1):
        status_lbl, missing_lbl = compute_cave_status(c, base_dir=base_dir)
        ptype_key = c.get("point_type") or ("spring" if is_spring_point(c) else "cave")
        ptype = POINT_TYPE_LABELS.get(ptype_key, "Пещера")
        surv_val = c.get("survey_file") or ("Есть" if c.get("has_survey") else "Нет")
        row_vals = [
            idx,
            c.get("name", ""),
            ptype,
            c.get("lat"),
            c.get("lon"),
            c.get("altitude"),
            c.get("length"),
            c.get("depth"),
            c.get("description", ""),
            surv_val,
            c.get("survey_image", ""),
            c.get("photo", ""),
            status_lbl,
            missing_lbl,
            c.get("note", ""),
            "Да" if c.get("admin_only") else "Нет",
        ]
        ws.append(row_vals)
        r_idx = idx + 1
        for col_i in range(1, len(headers) + 1):
            cell = ws.cell(row=r_idx, column=col_i)
            cell.font = Font(name="Segoe UI", size=10)
            cell.border = border
            wrap = (col_i in (9, 14, 15))
            cell.alignment = Alignment(vertical="top", wrap_text=wrap)
        ws.cell(row=r_idx, column=13).fill = status_fills.get(status_lbl, PatternFill())

    widths = [5, 24, 13, 12, 12, 11, 11, 13, 55, 24, 24, 24, 13, 28, 22, 13]
    for col_i, w_val in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col_i)].width = w_val

    dv = DataValidation(type="list", formula1='"Пещера,Понор,Выход воды,Арка,Грот,Воронка,Неизвестно"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"C2:C{max(len(items) + 50, 200)}")

    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:P{max(len(items) + 1, 1)}"


def export_catalog_excel(filepath: str, caves: list[dict], base_dir: str = ""):
    """Export caves and ponors/water outlets into two dedicated worksheets in Excel."""
    import openpyxl

    wb = openpyxl.Workbook()
    ws_caves = wb.active
    ws_caves.title = "Каталог пещер"

    cave_items = [c for c in caves if not is_hydro_point(c)]
    hydro_items = [c for c in caves if is_hydro_point(c)]

    _write_catalog_sheet(ws_caves, cave_items, base_dir=base_dir)
    ws_hydro = wb.create_sheet("Поноры и выходы ручьёв")
    _write_catalog_sheet(ws_hydro, hydro_items, base_dir=base_dir)

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    wb.save(filepath)


def save_caves_db(json_path: str, caves: list[dict]):
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    serializable = []
    for idx, c in enumerate(caves):
        ptype = c.get("point_type") or ("spring" if is_spring_name(c.get("name", "")) else "cave")
        serializable.append({
            "id": c.get("id") or f"cave_{idx + 1}",
            "name": c.get("name", f"Пещера {idx + 1}"),
            "point_type": ptype,
            "admin_only": bool(c.get("admin_only", ptype == "spring")),
            "lat": c.get("lat"),
            "lon": c.get("lon"),
            "altitude": c.get("altitude"),
            "length": c.get("length"),
            "depth": c.get("depth"),
            "has_survey": bool(c.get("has_survey", False)),
            "survey_file": c.get("survey_file", ""),
            "survey_image": c.get("survey_image", ""),
            "survey_segments": c.get("survey_segments", []),
            "photo": c.get("photo", ""),
            "description": c.get("description", ""),
            "note": c.get("note", ""),
            "color": c.get("color") or pick_cave_color(idx),
        })
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)


def load_sinkholes(json_path: str) -> list[dict]:
    if not os.path.exists(json_path):
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_sinkholes(json_path: str, sinkholes: list[dict]):
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sinkholes, f, ensure_ascii=False, indent=2)
