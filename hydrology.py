"""
Hydrological & hydrogeological analysis module for Caves3D.
Extracts continuous river thalwegs (Priority-Flood + D8 flow accumulation),
traces tributary hierarchy ("what flows into what"), identifies the deepest
incised main river trunk (regional/local erosion base), and caches results.
"""

import os
import json
import heapq
import pickle
import numpy as np
import rasterio

from cave_io import is_spring_point


def _trace_polylines(mask_cells: np.ndarray, next_flat: np.ndarray, acc: np.ndarray,
                     x_flat: np.ndarray, y_flat: np.ndarray, z_flat: np.ndarray,
                     w: int, z_offset: float) -> list[np.ndarray]:
    """
    Trace continuous downstream polylines over `mask_cells` without duplicating edges.
    Each polyline starts at a headwater (in-degree == 0 within `mask_cells`) or junction
    and walks downstream until leaving `mask_cells` or reaching an already-visited node.
    """
    n_cells = len(next_flat)
    in_deg = np.zeros(n_cells, dtype=np.int32)
    valid_idxs = np.flatnonzero(mask_cells)
    for idx in valid_idxs:
        tgt = int(next_flat[idx])
        if tgt >= 0 and mask_cells[tgt]:
            in_deg[tgt] += 1

    # Start from headwaters first, then junctions (so main channels trace smoothly)
    starts = [int(i) for i in valid_idxs if in_deg[i] == 0]
    visited_edge = np.zeros(n_cells, dtype=bool)
    polylines = []

    def walk_from(start_idx: int):
        pts = []
        cur = start_idx
        while cur >= 0 and mask_cells[cur]:
            pts.append([x_flat[cur], y_flat[cur], z_flat[cur] + z_offset])
            if visited_edge[cur]:
                break
            visited_edge[cur] = True
            nxt = int(next_flat[cur])
            if nxt < 0 or not mask_cells[nxt]:
                if nxt >= 0:
                    # Include confluence point for seamless visual connection
                    pts.append([x_flat[nxt], y_flat[nxt], z_flat[nxt] + z_offset])
                break
            cur = nxt
        if len(pts) >= 2:
            polylines.append(np.array(pts, dtype=np.float32))

    # Sort headwaters by downstream accumulation descending so major stems claim junctions
    starts.sort(key=lambda i: int(acc[i]), reverse=True)
    for s in starts:
        if not visited_edge[s]:
            walk_from(s)

    # Catch any remaining unvisited segments (e.g. cycles shouldn't exist, or junction leftovers)
    for idx in valid_idxs:
        i = int(idx)
        if not visited_edge[i]:
            walk_from(i)

    return polylines


def _priority_flood(z_m: np.ndarray, h: int, w: int) -> tuple[np.ndarray, list[int]]:
    """Priority-Flood depression filling (returns filled elevations and pop order)."""
    n_cells = h * w
    filled = z_m.copy()
    visited = np.zeros(n_cells, dtype=bool)
    pq = []
    heappush = heapq.heappush
    heappop = heapq.heappop

    for r in range(h):
        for c in (0, w - 1):
            idx = r * w + c
            visited[idx] = True
            heappush(pq, (filled[idx], idx))
    for c in range(1, w - 1):
        for r in (0, h - 1):
            idx = r * w + c
            visited[idx] = True
            heappush(pq, (filled[idx], idx))

    offsets = (-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1)
    eps = 1e-4
    pop_order = []
    append = pop_order.append

    while pq:
        z, idx = heappop(pq)
        append(idx)
        r, c = divmod(idx, w)
        if 0 < r < h - 1 and 0 < c < w - 1:
            for off in offsets:
                nidx = idx + off
                if not visited[nidx]:
                    visited[nidx] = True
                    nz = filled[nidx]
                    if nz <= z + eps:
                        nz = z + eps
                        filled[nidx] = nz
                    heappush(pq, (nz, nidx))
        else:
            for dr in (-1, 0, 1):
                nr = r + dr
                if 0 <= nr < h:
                    for dc in (-1, 0, 1):
                        nc = c + dc
                        if 0 <= nc < w:
                            nidx = nr * w + nc
                            if not visited[nidx]:
                                visited[nidx] = True
                                nz = filled[nidx]
                                if nz <= z + eps:
                                    nz = z + eps
                                    filled[nidx] = nz
                                heappush(pq, (nz, nidx))

    return filled, pop_order


def extract_dem_sinkholes(dem_path: str, min_depth_m: float = 2.0) -> list[dict]:
    """
    Automatically detect closed karst depressions (sinkholes) from a GeoTIFF DEM
    using Priority-Flood difference (filled - original >= min_depth_m), with caching.
    """
    cache_path = f"{dem_path}.sinkholes_{min_depth_m:.1f}.cache.pkl"
    if os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(dem_path):
        try:
            with open(cache_path, "rb") as cf:
                return pickle.load(cf)
        except Exception:
            pass

    from scipy.ndimage import label

    with rasterio.open(dem_path) as src:
        elev = np.flipud(src.read(1)).astype(np.float64)
        b = src.bounds

    h, w = elev.shape
    filled, _ = _priority_flood(elev.ravel(), h, w)
    diff = filled.reshape(h, w) - elev

    lat_rad = np.radians(43.8)
    m_per_deg_lon = 111320.0 * np.cos(lat_rad)
    m_per_deg_lat = 110574.0
    dx_m = float((b.right - b.left) * m_per_deg_lon / max(w - 1, 1))
    dy_m = float((b.top - b.bottom) * m_per_deg_lat / max(h - 1, 1))
    px_area = dx_m * dy_m

    lbl, n_comp = label(diff >= min_depth_m)
    sinkholes = []
    for comp_id in range(1, n_comp + 1):
        ys, xs = np.where(lbl == comp_id)
        if len(ys) == 0:
            continue
        # Center at deepest point of the depression
        best_i = int(np.argmax(diff[ys, xs]))
        cy_idx, cx_idx = int(ys[best_i]), int(xs[best_i])
        lon = float(b.left + cx_idx * (b.right - b.left) / max(w - 1, 1))
        lat = float(b.bottom + cy_idx * (b.top - b.bottom) / max(h - 1, 1))
        radius_m = float(np.clip(np.sqrt(len(ys) * px_area / np.pi), 22.0, 95.0))
        sinkholes.append({
            "name": f"Воронка ЦМР #{comp_id}",
            "lon": round(lon, 6),
            "lat": round(lat, 6),
            "depth_m": round(float(diff[cy_idx, cx_idx]), 1),
            "radius_m": round(radius_m, 1),
            "source": "dem",
        })

    try:
        with open(cache_path, "wb") as cf:
            pickle.dump(sinkholes, cf)
    except Exception:
        pass
    return sinkholes


def compute_river_network(dem_path: str, stream_acc: int = 350, major_acc: int = 4000) -> dict:
    """
    Compute (or load cached) river thalweg network and deepest main river trunk
    from a GeoTIFF DEM.
    """
    cache_path = f"{dem_path}.hydro_{stream_acc}_{major_acc}.cache.pkl"
    if os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(dem_path):
        try:
            with open(cache_path, "rb") as cf:
                return pickle.load(cf)
        except Exception:
            pass

    with rasterio.open(dem_path) as src:
        elev = np.flipud(src.read(1)).astype(np.float64)
        b = src.bounds

    h, w = elev.shape
    n_cells = h * w

    x_coords = np.linspace(b.left, b.right, w)
    y_coords = np.linspace(b.bottom, b.top, h)
    grid_x, grid_y = np.meshgrid(x_coords, y_coords)

    lat_rad = np.radians(43.8)
    m_per_deg_lon = 111320.0 * np.cos(lat_rad)
    m_per_deg_lat = 110574.0

    x_m = ((grid_x - float(b.left)) * m_per_deg_lon).ravel()
    y_m = ((grid_y - float(b.bottom)) * m_per_deg_lat).ravel()
    z_m = elev.ravel()

    # 1. Priority-Flood depression filling (with tiny epsilon so flats drain cleanly)
    filled, pop_order = _priority_flood(z_m, h, w)

    # 2. Vectorized D8 steepest descent & topological flow accumulation
    f2d = filled.reshape(h, w)
    best_slope = np.zeros((h, w), dtype=np.float64)
    next_idx = np.full((h, w), -1, dtype=np.int32)
    idx_grid = np.arange(n_cells, dtype=np.int32).reshape(h, w)
    dirs = [
        (-1, -1, 1.4142), (-1, 0, 1.0), (-1, 1, 1.4142),
        (0, -1, 1.0),                   (0, 1, 1.0),
        (1, -1, 1.4142),  (1, 0, 1.0),  (1, 1, 1.4142),
    ]
    inner = f2d[1:-1, 1:-1]
    for dr, dc, dist in dirs:
        nbr = f2d[1 + dr:h - 1 + dr, 1 + dc:w - 1 + dc]
        sl = (inner - nbr) / dist
        mask = sl > best_slope[1:-1, 1:-1]
        best_slope[1:-1, 1:-1][mask] = sl[mask]
        next_idx[1:-1, 1:-1][mask] = idx_grid[1 + dr:h - 1 + dr, 1 + dc:w - 1 + dc][mask]

    next_flat = next_idx.ravel()
    acc = np.ones(n_cells, dtype=np.int32)
    for idx in reversed(pop_order):
        tgt = int(next_flat[idx])
        if tgt >= 0:
            acc[tgt] += acc[idx]

    # 3. Identify deepest / main incised river outlet & trace main stem upstream
    # Build upstream adjacency only for stream cells (acc >= stream_acc)
    stream_mask = acc >= stream_acc
    outlets = []
    for r in range(h):
        for c in range(w):
            if r == 0 or r == h - 1 or c == 0 or c == w - 1:
                idx = r * w + c
                if acc[idx] >= major_acc:
                    outlets.append((float(z_m[idx]), -int(acc[idx]), idx))

    # Pick lowest elevation outlet (deepest erosion base; tie-break by largest basin)
    if not outlets:
        # Fallback to max acc cell on boundary
        for r in range(h):
            for c in range(w):
                if r == 0 or r == h - 1 or c == 0 or c == w - 1:
                    idx = r * w + c
                    if acc[idx] >= stream_acc:
                        outlets.append((float(z_m[idx]), -int(acc[idx]), idx))

    outlets.sort()
    deepest_outlet_idx = outlets[0][2] if outlets else int(np.argmax(acc))
    deepest_z = float(z_m[deepest_outlet_idx])

    # Build upstream parent list on stream_mask to walk upstream along main trunk
    parents = {}
    for idx in np.flatnonzero(stream_mask):
        i = int(idx)
        tgt = int(next_flat[i])
        if tgt >= 0:
            parents.setdefault(tgt, []).append(i)

    main_mask = np.zeros(n_cells, dtype=bool)
    main_pts = []
    cur = deepest_outlet_idx
    seen_main = set()
    while cur is not None and cur not in seen_main:
        seen_main.add(cur)
        main_mask[cur] = True
        main_pts.append([x_m[cur], y_m[cur], z_m[cur] + 7.5])
        up_list = [p for p in parents.get(cur, []) if stream_mask[p]]
        if not up_list:
            break
        # At each confluence, follow the upstream tributary with largest drainage area
        cur = max(up_list, key=lambda p: int(acc[p]))

    main_pts.reverse()
    main_lines = [np.array(main_pts, dtype=np.float32)] if len(main_pts) >= 2 else []

    major_mask = (acc >= major_acc) & (~main_mask)
    minor_mask = stream_mask & (~major_mask) & (~main_mask)

    major_lines = _trace_polylines(major_mask, next_flat, acc, x_m, y_m, z_m, w, z_offset=5.5)
    minor_lines = _trace_polylines(minor_mask, next_flat, acc, x_m, y_m, z_m, w, z_offset=3.8)

    r_out, c_out = divmod(deepest_outlet_idx, w)
    out_lat = float(b.bottom + (r_out / (h - 1)) * (b.top - b.bottom))
    out_lon = float(b.left + (c_out / (w - 1)) * (b.right - b.left))

    result = {
        "main_lines": main_lines,
        "major_lines": major_lines,
        "minor_lines": minor_lines,
        "stats": {
            "deepest_z": round(deepest_z, 1),
            "max_z": round(float(np.max(z_m)), 1),
            "deepest_acc": int(acc[deepest_outlet_idx]),
            "deepest_lat": round(out_lat, 4),
            "deepest_lon": round(out_lon, 4),
            "major_count": len(major_lines),
            "minor_count": len(minor_lines),
            "outlets_count": len(outlets),
        },
    }

    try:
        with open(cache_path, "wb") as cf:
            pickle.dump(result, cf, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass

    return result


def load_river_names(json_path: str) -> dict[str, str]:
    if not os.path.exists(json_path):
        return {}
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_river_names(json_path: str, names: dict[str, str]):
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(names, f, ensure_ascii=False, indent=2)


def find_nearest_river(hydro_data: dict, x_m: float, y_m: float, max_dist_m: float = 150.0):
    """
    Find the closest river/stream polyline to (x_m, y_m).
    Returns dict {stream_id, tier, bed_z, dist_m} or None.
    """
    if not hydro_data:
        return None

    tiers = (
        ("main", "Главная глубокозаложенная река", hydro_data.get("main_lines", [])),
        ("major", "Крупный приток / река", hydro_data.get("major_lines", [])),
        ("minor", "Ручей / малый тальвег", hydro_data.get("minor_lines", [])),
    )

    best = None
    best_d2 = max_dist_m * max_dist_m

    for prefix, tier_label, lines in tiers:
        for idx, arr in enumerate(lines):
            if len(arr) == 0:
                continue
            dx = arr[:, 0] - x_m
            dy = arr[:, 1] - y_m
            d2 = dx * dx + dy * dy
            min_i = int(np.argmin(d2))
            val_d2 = float(d2[min_i])
            if val_d2 <= best_d2:
                best_d2 = val_d2
                best = {
                    "stream_id": f"{prefix}_{idx}",
                    "tier": tier_label,
                    "bed_z": round(float(arr[min_i, 2]), 1),
                    "dist_m": round(float(np.sqrt(val_d2)), 1),
                }

    return best
