import sys
import os
import json
import time
import shutil
import datetime
import numpy as np
import rasterio
import matplotlib
import vtk
from matplotlib.colors import LightSource

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QCheckBox, QSlider, QLabel, QGroupBox, QDialog,
    QScrollArea, QFrame, QSplitter, QPushButton, QLineEdit, QSizePolicy,
    QComboBox, QFormLayout, QDialogButtonBox, QTextEdit, QMessageBox, QFileDialog,
    QToolTip
)
from PyQt6.QtCore import Qt, QTimer, QEvent
from PyQt6.QtGui import QPixmap, QFont

import pyvista as pv
from pyvistaqt import QtInteractor

from cave_io import (
    load_caves_db, save_caves_db, pick_cave_color, resolve_marker_color,
    parse_float, parse_lox_file, export_catalog_excel,
    sync_from_catalog_excel, remove_waypoints_from_gdb,
    load_sinkholes, save_sinkholes,
    is_ponor_point, is_hydro_point, POINT_TYPE_LABELS,
)
from cave_table_window import CaveTableWindow
from hydrology import (
    compute_river_network,
    extract_dem_sinkholes,
    is_spring_point,
    load_river_names,
    save_river_names,
    find_nearest_river,
)

# Enable anti-aliasing for crisp contour lines and 3D geometry
pv.global_theme.multi_samples = 4


def compute_terrain_colors(elev_top_down: np.ndarray, dx_m: float, dy_m: float) -> np.ndarray:
    """
    Compute terrain hypsometry + NW hillshade matching SpeleoPoisk (relief_manager.py):
    LightSource(azdeg=315, altdeg=45) with matplotlib 'terrain' colormap and
    overlay blending (vert_exag=1.8).

    Expects top-down raster (row 0 = North), then flips vertically to match
    bottom-up pv.StructuredGrid points in Fortran order (N, 3) uint8.
    """
    ls = LightSource(azdeg=315, altdeg=45)
    cmap = matplotlib.colormaps["terrain"]
    rgb = ls.shade(
        elev_top_down.astype(np.float32),
        cmap=cmap,
        blend_mode="overlay",
        vert_exag=1.8,
        dx=dx_m,
        dy=dy_m,
    )
    rgb_u8 = np.flipud((rgb[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8))
    return np.column_stack([
        rgb_u8[:, :, 0].ravel(order='F'),
        rgb_u8[:, :, 1].ravel(order='F'),
        rgb_u8[:, :, 2].ravel(order='F'),
    ])


class CollapsibleSection(QWidget):
    """Expandable/collapsible accordion section for long lists (e.g. ~50 caves)."""
    def __init__(self, title: str, expanded: bool = False, parent=None):
        super().__init__(parent)
        self._base_title = title
        self._expanded = expanded

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.frame = QFrame()
        self.frame.setObjectName("CollapsibleFrame")
        frame_layout = QVBoxLayout(self.frame)
        frame_layout.setContentsMargins(8, 8, 8, 8)
        frame_layout.setSpacing(6)

        self.toggle_btn = QPushButton()
        self.toggle_btn.setObjectName("AccordionHeader")
        self.toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_btn.setFlat(True)
        self.toggle_btn.clicked.connect(self.toggle)
        frame_layout.addWidget(self.toggle_btn)

        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(2, 4, 2, 2)
        self.content_layout.setSpacing(6)
        frame_layout.addWidget(self.content_widget)

        outer.addWidget(self.frame)
        self.set_expanded(expanded)

    def set_title(self, title: str):
        self._base_title = title
        self._update_header_text()

    def _update_header_text(self):
        arrow = "▼" if self._expanded else "▶"
        self.toggle_btn.setText(f"{arrow}  {self._base_title}")

    def set_expanded(self, expanded: bool):
        self._expanded = expanded
        self.content_widget.setVisible(expanded)
        self._update_header_text()

    def toggle(self):
        self.set_expanded(not self._expanded)


class PlanViewerDialog(QDialog):
    """Resizable viewer for 2D cave survey plan/section images."""
    def __init__(self, title: str, image_path: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Топосъёмка (план / разрез): {title}")
        self.resize(900, 680)
        self.setStyleSheet("QDialog { background-color: #ffffff; color: #1f2328; }")
        self._pixmap = QPixmap(image_path)
        self._scale = 1.0

        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        btn_fit = QPushButton("По размеру окна")
        btn_in = QPushButton("Увеличить (+)")
        btn_out = QPushButton("Уменьшить (−)")
        for b in (btn_fit, btn_in, btn_out):
            b.setStyleSheet(
                "QPushButton { background-color: #f6f8fa; color: #1f2328; border: 1px solid #d0d7de; "
                "border-radius: 5px; padding: 5px 10px; }"
                "QPushButton:hover { background-color: #eaeef2; }"
            )
        btn_fit.clicked.connect(self._fit_window)
        btn_in.clicked.connect(lambda: self._zoom(1.25))
        btn_out.clicked.connect(lambda: self._zoom(0.8))
        bar.addWidget(btn_fit)
        bar.addWidget(btn_in)
        bar.addWidget(btn_out)
        bar.addStretch()
        layout.addLayout(bar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.img_lbl = QLabel()
        self.img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.setWidget(self.img_lbl)
        layout.addWidget(self.scroll, 1)
        QTimer.singleShot(0, self._fit_window)

    def _fit_window(self):
        if self._pixmap.isNull():
            self.img_lbl.setText("Не удалось загрузить изображение плана.")
            return
        vp = self.scroll.viewport().size()
        w = max(200, vp.width() - 16)
        h = max(200, vp.height() - 16)
        self._scale = min(w / self._pixmap.width(), h / self._pixmap.height(), 1.0)
        self._apply_scale()

    def _zoom(self, factor: float):
        if self._pixmap.isNull():
            return
        self._scale = max(0.1, min(5.0, self._scale * factor))
        self._apply_scale()

    def _apply_scale(self):
        tw = max(1, int(self._pixmap.width() * self._scale))
        th = max(1, int(self._pixmap.height() * self._scale))
        self.img_lbl.setPixmap(
            self._pixmap.scaled(tw, th, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )


class CaveInfoDialog(QDialog):
    """Popup window displayed on clicking a cave entrance in 3D."""
    def __init__(self, cave_data, parent=None):
        super().__init__(parent)
        self.cave_data = cave_data
        self.photo_changed = False
        self.asset_changed = False
        is_spring = is_spring_point(cave_data)
        is_ponor = is_ponor_point(cave_data)
        ptype = cave_data.get('point_type') or ('spring' if is_spring else 'cave')
        kind_titles = {
            "cave": "Пещера",
            "ponor": "Понор",
            "spring": "Выход подземных вод",
            "arch": "Арка",
            "grotto": "Грот",
            "unknown": "Объект (тип не уточнён)",
        }
        kind_title = kind_titles.get(ptype, "Пещера")
        self.setWindowTitle(f"{kind_title}: {cave_data.get('name', 'Без названия')}")
        self.resize(450, 660)
        self.setMinimumSize(420, 560)
        self.setStyleSheet("""
            QDialog { background-color: #ffffff; color: #1f2328; }
            QLabel { color: #1f2328; font-size: 13px; background: transparent; }
            QGroupBox {
                background-color: #f6f8fa;
                color: #1f2328;
                border: 1px solid #d0d7de;
                border-radius: 6px;
                margin-top: 10px;
                padding: 12px 10px 10px 10px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
        """)

        layout = QVBoxLayout(self)

        title_lbl = QLabel(cave_data.get('name', 'Пещера'))
        title_font = QFont()
        title_font.setPointSize(15)
        title_font.setBold(True)
        title_lbl.setFont(title_font)
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_lbl)

        self.photo_lbl = QLabel()
        self.photo_lbl.setFixedSize(400, 260)
        self.photo_lbl.setStyleSheet(
            "background-color: #f6f8fa; color: #57606a; border-radius: 4px; border: 1px solid #d0d7de;"
        )
        self.photo_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._load_photo_pixmap()
        layout.addWidget(self.photo_lbl)

        if parent is not None and getattr(parent, "is_editor_mode", False):
            edit_media_row = QHBoxLayout()
            edit_media_row.setSpacing(6)
            btn_style = (
                "QPushButton { background-color: #f6f8fa; color: #1f2328; border: 1px solid #d0d7de; "
                "border-radius: 5px; padding: 5px 10px; font-weight: 500; }"
                "QPushButton:hover { background-color: #eaeef2; }"
            )
            btn_change_photo = QPushButton("📷 Сменить фото")
            btn_change_photo.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_change_photo.setStyleSheet(btn_style)
            btn_change_photo.clicked.connect(self._change_photo)
            edit_media_row.addWidget(btn_change_photo, 1)

            btn_attach_plan = QPushButton("📐 План / разрез")
            btn_attach_plan.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_attach_plan.setStyleSheet(btn_style)
            btn_attach_plan.clicked.connect(self._change_plan)
            edit_media_row.addWidget(btn_attach_plan, 1)
            layout.addLayout(edit_media_row)

        info_box = QGroupBox("Параметры полости")
        box_layout = QVBoxLayout(info_box)

        z_val = cave_data.get('altitude')
        dem_z = cave_data.get('dem_altitude')
        depth_val = cave_data.get('depth')
        length_val = cave_data.get('length')
        survey_val = cave_data.get('has_survey', False)
        survey_file = os.path.basename(cave_data.get('survey_file', '')) if cave_data.get('survey_file') else ''
        if survey_val:
            survey_str = f"Есть в проекте ({survey_file})" if survey_file else "Есть в проекте"
        else:
            survey_str = "Отсутствует (требуется съемка)"
        survey_color = "#1a7f37" if survey_val else "#bc4c00"

        disp_z = z_val if z_val is not None else dem_z
        z_str = f"{disp_z:.0f} м" if disp_z is not None else "н/д"
        depth_str = f"{depth_val:.0f} м" if depth_val is not None else "н/д"
        length_str = f"{length_val:.0f} м" if length_val is not None else "н/д"

        box_layout.addWidget(QLabel(f"<b>Высота:</b> {z_str}"))
        if ptype not in ("spring", "ponor", "arch", "grotto"):
            box_layout.addWidget(QLabel(f"<b>Амплитуда (глубина):</b> {depth_str}"))
            box_layout.addWidget(QLabel(f"<b>Протяженность:</b> {length_str}"))

        plan_rel = (cave_data.get('survey_image') or '').strip()
        has_plan = bool(plan_rel and self._resolve_asset_path(plan_rel, "plans"))
        if ptype not in ("spring", "ponor", "arch", "grotto") or has_plan or survey_val:
            surv_row = QHBoxLayout()
            surv_row.setContentsMargins(0, 0, 0, 0)
            surv_row.setSpacing(6)
            surv_row.addWidget(QLabel("<b>Топосъемка:</b>"))
            if has_plan:
                btn_open_plan = QPushButton("Есть (открыть план/разрез)")
                btn_open_plan.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_open_plan.setFlat(True)
                btn_open_plan.setStyleSheet(
                    "QPushButton { color: #1a7f37; font-weight: bold; text-decoration: underline; "
                    "border: none; background: transparent; padding: 0; text-align: left; }"
                    "QPushButton:hover { color: #0969da; }"
                )
                btn_open_plan.clicked.connect(self._open_survey_plan)
                surv_row.addWidget(btn_open_plan, 1)
            else:
                lbl_s = QLabel(f"<span style='color:{survey_color}; font-weight:bold;'>{survey_str}</span>")
                surv_row.addWidget(lbl_s, 1)
            self.survey_link_btn = btn_open_plan if has_plan else None
            box_layout.addLayout(surv_row)
        else:
            self.survey_link_btn = None
        note_val = (cave_data.get('note') or '').strip()
        if note_val:
            note_lbl = QLabel(f"<b>Примечание:</b> {note_val}")
            note_lbl.setWordWrap(True)
            box_layout.addWidget(note_lbl)

        layout.addWidget(info_box)

        desc_val = (cave_data.get('description') or '').strip()
        if desc_val:
            desc_box = QGroupBox("Описание")
            d_layout = QVBoxLayout(desc_box)
            desc_edit = QTextEdit()
            desc_edit.setReadOnly(True)
            desc_edit.setPlainText(desc_val)
            desc_edit.setMinimumHeight(110)
            desc_edit.setStyleSheet(
                "QTextEdit { background-color: #ffffff; color: #1f2328; "
                "border: 1px solid #d0d7de; border-radius: 4px; padding: 6px; font-weight: normal; }"
            )
            d_layout.addWidget(desc_edit)
            layout.addWidget(desc_box)

    @staticmethod
    def _resolve_asset_path(raw_path: str, subfolder: str) -> str:
        p = (raw_path or '').strip()
        if not p or p.lower() in ('nan', 'none', 'null', '—', '-'):
            return ''
        base_dir = os.path.dirname(os.path.abspath(__file__))
        norm_rel = p.replace('\\', '/')
        cand = os.path.join(base_dir, *norm_rel.split('/')) if not os.path.isabs(p) else p
        if not os.path.exists(cand):
            cand = os.path.join(base_dir, 'data', subfolder, os.path.basename(norm_rel))
        return cand if os.path.exists(cand) else ''

    def _load_photo_pixmap(self):
        photo_path = self._resolve_asset_path(self.cave_data.get('photo', ''), 'photos')
        if photo_path:
            pix = QPixmap(photo_path).scaled(
                420, 260, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.photo_lbl.setPixmap(pix)
        else:
            self.photo_lbl.setPixmap(QPixmap())
            self.photo_lbl.setText("[ Фотография входа отсутствует ]")

    def _copy_asset(self, title: str, file_filter: str, subfolder: str, field: str) -> bool:
        path, _ = QFileDialog.getOpenFileName(self, title, "", file_filter)
        if not path:
            return False
        base_dir = os.path.dirname(os.path.abspath(__file__))
        target_dir = os.path.join(base_dir, "data", subfolder)
        os.makedirs(target_dir, exist_ok=True)
        ext = os.path.splitext(path)[1].lower() or ".jpg"
        cid = self.cave_data.get("id") or "cave"
        safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in cid)
        dst_path = os.path.join(target_dir, f"{safe_id}{ext}")
        if os.path.abspath(path) != os.path.abspath(dst_path):
            shutil.copy2(path, dst_path)
        self.cave_data[field] = os.path.join("data", subfolder, f"{safe_id}{ext}")
        self.asset_changed = True
        return True

    def _change_photo(self):
        if self._copy_asset("Выбрать фото входа", "Изображения (*.jpg *.jpeg *.png *.bmp *.webp)", "photos", "photo"):
            self.photo_changed = True
            self._load_photo_pixmap()

    def _change_plan(self):
        if self._copy_asset(
            "Выбрать план / разрез топосъёмки",
            "Планы и схемы (*.pdf *.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)",
            "plans",
            "survey_image",
        ):
            if self.survey_link_btn is not None:
                self.survey_link_btn.setText("Есть (открыть план/разрез)")
            QMessageBox.information(self, "План / разрез", "Файл топосъёмки прикреплён.")

    def _open_survey_plan(self):
        plan_path = self._resolve_asset_path(self.cave_data.get('survey_image', ''), 'plans')
        if not plan_path:
            QMessageBox.information(self, "Топосъёмка", "Файл плана/разреза не найден.")
            return
        if plan_path.lower().endswith(".pdf"):
            try:
                os.startfile(plan_path)
            except Exception as exc:
                QMessageBox.warning(self, "Открытие PDF", f"Не удалось открыть PDF:\n{exc}")
            return
        dlg = PlanViewerDialog(self.cave_data.get("name", ""), plan_path, parent=self)
        dlg.exec()


class AddPointDialog(QDialog):
    """Quick dialog for adding a new cave or water outlet by clicking on the map."""
    def __init__(self, lat: float, lon: float, dem_z: float | None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Новая точка на карте")
        self.setFixedWidth(380)
        self.setStyleSheet("""
            QDialog { background-color: #ffffff; color: #1f2328; font-family: 'Segoe UI', sans-serif; font-size: 13px; }
            QLineEdit, QComboBox {
                background-color: #ffffff; color: #1f2328;
                border: 1px solid #d0d7de; border-radius: 5px; padding: 5px 8px;
            }
            QPushButton {
                background-color: #f6f8fa; color: #1f2328;
                border: 1px solid #d0d7de; border-radius: 5px; padding: 6px 12px;
            }
        """)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(8)

        z_txt = f"{dem_z:.1f} м" if dem_z is not None else "вне ЦМР"
        coords_lbl = QLabel(f"{lat:.6f}° N, {lon:.6f}° E  (ЦМР: {z_txt})")
        coords_lbl.setStyleSheet("color: #57606a;")
        form.addRow("Координаты:", coords_lbl)

        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText("Например: Вынырок-2 или Пещера Новая")
        form.addRow("Название:", self.edit_name)

        self.combo_type = QComboBox()
        self.combo_type.addItems(["Выход подземных вод (источник)", "Понор", "Пещера", "Арка", "Грот", "Неизвестно"])
        self.combo_type.currentIndexChanged.connect(self._on_type_changed)
        form.addRow("Тип объекта:", self.combo_type)

        self.chk_admin_only = QCheckBox("Скрыть от обычных вьюверов (только админ)")
        self.chk_admin_only.setChecked(True)
        form.addRow("", self.chk_admin_only)

        self.edit_length = QLineEdit()
        self.edit_length.setPlaceholderText("необязательно")
        form.addRow("Длина (м):", self.edit_length)

        self.edit_depth = QLineEdit()
        self.edit_depth.setPlaceholderText("необязательно")
        form.addRow("Амплитуда (м):", self.edit_depth)

        self.edit_note = QLineEdit()
        self.edit_note.setPlaceholderText("например: возможный выход Мории")
        form.addRow("Примечание:", self.edit_note)

        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._on_type_changed(0)

    def _on_type_changed(self, idx: int):
        is_spring = (idx == 0)
        is_cave = (idx == 2)
        self.chk_admin_only.setChecked(is_spring)
        self.edit_length.setEnabled(is_cave)
        self.edit_depth.setEnabled(is_cave)

    def get_values(self) -> dict:
        idx = self.combo_type.currentIndex()
        ptype = ("spring", "ponor", "cave", "arch", "grotto", "unknown")[idx]
        is_cave = (ptype == "cave")
        return {
            "name": self.edit_name.text().strip(),
            "point_type": ptype,
            "admin_only": self.chk_admin_only.isChecked(),
            "length": parse_float(self.edit_length.text()) if is_cave else None,
            "depth": parse_float(self.edit_depth.text()) if is_cave else None,
            "note": self.edit_note.text().strip(),
        }


class RiverInfoDialog(QDialog):
    """Popup on clicking a river/stream thalweg; allows manual naming in Editor mode."""
    def __init__(self, river_info: dict, current_name: str, is_editor: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Водоток (тальвег)")
        self.setFixedWidth(360)
        self.setStyleSheet("""
            QDialog { background-color: #ffffff; color: #1f2328; font-family: 'Segoe UI', sans-serif; font-size: 13px; }
            QLineEdit {
                background-color: #ffffff; color: #1f2328;
                border: 1px solid #d0d7de; border-radius: 5px; padding: 5px 8px;
            }
            QPushButton {
                background-color: #f6f8fa; color: #1f2328;
                border: 1px solid #d0d7de; border-radius: 5px; padding: 6px 12px;
            }
        """)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(8)

        title = current_name if current_name else "Безымянный водоток"
        lbl_title = QLabel(f"<b>{title}</b>")
        lbl_title.setStyleSheet("font-size: 14px; color: #0d47a1;")
        form.addRow("Название:", lbl_title)
        form.addRow("Категория:", QLabel(river_info.get("tier", "—")))
        form.addRow("Отметка русла:", QLabel(f"{river_info.get('bed_z', '—')} м"))

        self.edit_name = None
        if is_editor:
            self.edit_name = QLineEdit(current_name)
            self.edit_name.setPlaceholderText("Введите название реки/ручья...")
            form.addRow("Задать имя:", self.edit_name)

        layout.addLayout(form)

        if is_editor:
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(self.accept)
            buttons.rejected.connect(self.reject)
            layout.addWidget(buttons)
        else:
            btn_ok = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
            btn_ok.accepted.connect(self.accept)
            layout.addWidget(btn_ok)

    def get_name(self) -> str:
        return self.edit_name.text().strip() if self.edit_name is not None else ""


class Caves3DApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Caves3D — Спелеологический 3D-комплекс (Дженту)")
        self.resize(1360, 850)

        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.dem_path = os.path.join(self.base_dir, 'data', 'terrain', 'dzentu_dem_expanded.tif')
        self.db_path = os.path.join(self.base_dir, 'data', 'caves_db.json')
        self.catalog_path = os.path.join(self.base_dir, 'data', 'caves_catalog.xlsx')
        self.gdb_path = os.path.join(self.base_dir, 'data', 'caves', 'дженту-пещеры-доделать.gdb')
        self.project_state_path = os.path.join(self.base_dir, 'data', 'project_state.json')
        if os.path.exists(self.project_state_path):
            try:
                with open(self.project_state_path, "r", encoding="utf-8") as _psf:
                    _saved_dem = json.load(_psf).get("dem_path")
                if _saved_dem:
                    _cand_dem = _saved_dem if os.path.isabs(_saved_dem) else os.path.join(self.base_dir, _saved_dem)
                    if os.path.exists(_cand_dem):
                        self.dem_path = _cand_dem
            except Exception:
                pass
        self.sinkholes_path = os.path.join(self.base_dir, 'data', 'sinkholes.json')
        self.manual_sinkholes = load_sinkholes(self.sinkholes_path)
        self.dem_sinkholes = []
        self._last_catalog_mtime = (
            os.path.getmtime(self.catalog_path) if os.path.exists(self.catalog_path) else 0.0
        )
        self.river_names_path = os.path.join(self.base_dir, 'data', 'river_names.json')
        self.river_names = load_river_names(self.river_names_path)

        # Load persisted project caves DB if present, otherwise seed default Dzentu points
        loaded_caves = load_caves_db(self.db_path)
        if loaded_caves is not None:
            self.caves = loaded_caves
        else:
            self.caves = [
                {
                    "id": "moriya",
                    "name": "Пещера Мория",
                    "lon": 40.7845,
                    "lat": 43.7995,
                    "altitude": 2330.0,
                    "depth": 580.0,
                    "length": 6500.0,
                    "has_survey": True,
                    "survey_file": "",
                    "survey_segments": [],
                    "color": "#00838F",
                    "photo": ""
                },
                {
                    "id": "south_elephant",
                    "name": "Пещера Южный Слон",
                    "lon": 40.7710,
                    "lat": 43.8050,
                    "altitude": 1730.0,
                    "depth": 80.0,
                    "length": 1070.0,
                    "has_survey": True,
                    "survey_file": "",
                    "survey_segments": [],
                    "color": "#D97706",
                    "photo": ""
                },
                {
                    "id": "perlamutrovaya",
                    "name": "Пещера Дженту (Перламутровая)",
                    "lon": 40.7780,
                    "lat": 43.7920,
                    "altitude": 2200.0,
                    "depth": 45.0,
                    "length": 520.0,
                    "has_survey": False,
                    "survey_file": "",
                    "survey_segments": [],
                    "color": "#C2185B",
                    "photo": ""
                }
            ]

        self.table_window = None
        self.is_editor_mode = False
        self._adding_point_mode = False

        self.elev_grid = None
        self.dem_bounds = None
        self.mesh_terrain = None
        self.dem_width_m = 0.0
        self.dem_height_m = 0.0
        self.dx_m = 25.0
        self.dy_m = 25.0

        self.actor_terrain = None
        self.actor_contours_minor = None
        self.actor_contours_major = None
        self.actor_sinkholes = None
        self.contour_cache = {}
        self.current_contour_step = None
        self._active_contour_box = None

        self.hydro_data = None
        self.actor_hydro_main = None
        self.actor_hydro_major = None
        self.actor_hydro_minor = None
        self.actor_ponors = {}
        self.actor_springs = {}
        self.actor_highlight = None
        self._highlighted_cave_id = None

        # If data/caves_catalog.xlsx was edited after caves_db.json, apply those edits automatically
        self._sync_from_catalog_if_newer(on_startup=True)

        self._lod_timer = QTimer(self)
        self._lod_timer.setSingleShot(True)
        self._lod_timer.setInterval(160)
        self._lod_timer.timeout.connect(self.update_adaptive_contours)

        self.actor_caves = {}
        self.actor_markers = {}
        self.cave_rows = {}

        self.init_ui()
        self.load_3d_data()

    def init_ui(self):
        self.setStyleSheet("QMainWindow { background-color: #ffffff; }")

        main_widget = QWidget()
        main_widget.setStyleSheet("background-color: #ffffff;")
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setStyleSheet("QSplitter::handle { background-color: #d0d7de; width: 2px; }")
        main_layout.addWidget(splitter)

        # Left 3D Viewport (White theme)
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#ffffff")
        self.plotter.add_axes(xlabel="E", ylabel="N", zlabel="Z", color="#1f2328")
        splitter.addWidget(self.plotter.interactor)

        # Right Panel (Layer Manager — White theme)
        panel = QWidget()
        panel.setMinimumWidth(340)
        panel.setMaximumWidth(420)
        panel.setStyleSheet("""
            QWidget {
                background-color: #f8f9fa;
                color: #1f2328;
                font-family: 'Segoe UI', sans-serif;
                font-size: 13px;
            }
            QGroupBox, QFrame#CollapsibleFrame {
                background-color: #ffffff;
                border: 1px solid #d0d7de;
                border-radius: 6px;
            }
            QGroupBox {
                margin-top: 12px;
                font-weight: bold;
                padding: 12px 10px 10px 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: #1f2328;
            }
            QGroupBox::indicator {
                width: 15px;
                height: 15px;
            }
            QPushButton#AccordionHeader {
                text-align: left;
                font-weight: bold;
                font-size: 13px;
                color: #1f2328;
                background-color: transparent;
                border: none;
                padding: 4px 2px;
            }
            QPushButton#AccordionHeader:hover {
                color: #0969da;
            }
            QPushButton#PrimaryBtn {
                background-color: #0969da;
                color: #ffffff;
                border: 1px solid #0969da;
                border-radius: 6px;
                padding: 7px 10px;
                font-weight: 600;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #0860ca;
            }
            QPushButton#SecondaryBtn {
                background-color: #ffffff;
                color: #1f2328;
                border: 1px solid #d0d7de;
                border-radius: 6px;
                padding: 7px 10px;
                font-weight: 500;
            }
            QPushButton#SecondaryBtn:hover {
                background-color: #f3f4f6;
            }
            QPushButton#SecondaryBtn:checked {
                background-color: #ddf4ff;
                border-color: #0969da;
                color: #0550ae;
                font-weight: 600;
            }
            QPushButton#CaveItemBtn {
                background-color: transparent;
                color: #1f2328;
                border: none;
                border-radius: 4px;
                padding: 2px 4px;
                text-align: left;
                font-weight: normal;
            }
            QPushButton#CaveItemBtn:hover {
                background-color: #ddf4ff;
                color: #0550ae;
            }
            QPushButton#CaveItemBtn[active="true"] {
                background-color: #ddf4ff;
                color: #0550ae;
                font-weight: 600;
            }
            QCheckBox {
                font-size: 13px;
                font-weight: normal;
                spacing: 8px;
                color: #1f2328;
                background-color: transparent;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
            }
            QLineEdit {
                background-color: #ffffff;
                color: #1f2328;
                border: 1px solid #d0d7de;
                border-radius: 5px;
                padding: 5px 8px;
            }
            QLineEdit:focus {
                border: 1px solid #0969da;
            }
            QScrollArea {
                background-color: #ffffff;
                border: 1px solid #eaeef2;
                border-radius: 4px;
            }
            QSlider::groove:horizontal {
                height: 4px;
                background: #d0d7de;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #0969da;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #ffffff;
                border: 2px solid #0969da;
                width: 14px;
                height: 14px;
                margin-top: -6px;
                margin-bottom: -6px;
                border-radius: 8px;
            }
        """)

        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(12, 12, 12, 12)
        panel_layout.setSpacing(10)

        # Header
        hdr = QLabel("Управление слоями 3D")
        hdr.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        panel_layout.addWidget(hdr)

        # Camera Views Group (Instant Top-Down Plan + 3D + Hand Pan buttons)
        grp_view = QGroupBox("Вид камеры")
        grp_view_layout = QVBoxLayout(grp_view)
        grp_view_layout.setSpacing(6)

        v_layout = QHBoxLayout()
        v_layout.setSpacing(8)

        self.btn_top_view = QPushButton("План сверху (2D)")
        self.btn_top_view.setObjectName("PrimaryBtn")
        self.btn_top_view.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_top_view.setToolTip("Мгновенный ортогональный вид сверху (план)")
        self.btn_top_view.clicked.connect(self.set_top_view)
        v_layout.addWidget(self.btn_top_view)

        self.btn_3d_view = QPushButton("3D вид")
        self.btn_3d_view.setObjectName("SecondaryBtn")
        self.btn_3d_view.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_3d_view.setToolTip("Вернуться к объёмному 3D-виду")
        self.btn_3d_view.clicked.connect(self.set_3d_view)
        v_layout.addWidget(self.btn_3d_view)

        grp_view_layout.addLayout(v_layout)

        self.btn_section_z = QPushButton("Сечение (2D)")
        self.btn_section_z.setObjectName("SecondaryBtn")
        self.btn_section_z.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_section_z.setToolTip("Ортогональный вид сбоку (горизонтальное сечение по оси Z — глубина/высота)")
        self.btn_section_z.clicked.connect(self.set_section_z_view)
        grp_view_layout.addWidget(self.btn_section_z)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)

        self.btn_pan_hand = QPushButton("✋ Ладошка")
        self.btn_pan_hand.setObjectName("SecondaryBtn")
        self.btn_pan_hand.setCheckable(True)
        self.btn_pan_hand.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pan_hand.setToolTip("Перемещение по карте левой кнопкой мыши")
        self.btn_pan_hand.toggled.connect(self.set_pan_mode)
        nav_row.addWidget(self.btn_pan_hand, 1)

        self.btn_arrow_select = QPushButton("↖ Стрелочка")
        self.btn_arrow_select.setObjectName("SecondaryBtn")
        self.btn_arrow_select.setCheckable(True)
        self.btn_arrow_select.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_arrow_select.setToolTip("Режим выбора: двойной клик по объекту на карте открывает его карточку")
        self.btn_arrow_select.toggled.connect(self.set_arrow_mode)
        nav_row.addWidget(self.btn_arrow_select, 1)

        grp_view_layout.addLayout(nav_row)

        panel_layout.addWidget(grp_view)

        # Terrain Layer (master checkable group toggles surface + contours together)
        self.grp_terrain = QGroupBox("Рельеф поверхности (DEM)")
        self.grp_terrain.setCheckable(True)
        self.grp_terrain.setChecked(True)
        self.grp_terrain.toggled.connect(self.toggle_all_terrain)
        t_layout = QVBoxLayout(self.grp_terrain)
        t_layout.setSpacing(6)

        self.chk_terrain = QCheckBox("Показать поверхность рельефа")
        self.chk_terrain.setChecked(True)
        self.chk_terrain.toggled.connect(self.toggle_terrain)
        t_layout.addWidget(self.chk_terrain)

        self.chk_contours = QCheckBox("Горизонтали (авто по масштабу)")
        self.chk_contours.setChecked(True)
        self.chk_contours.toggled.connect(self.toggle_contours)
        t_layout.addWidget(self.chk_contours)

        self.lbl_contour_step = QLabel("Текущий шаг: 100 м (утолщ. 500 м)")
        self.lbl_contour_step.setStyleSheet("margin-left: 22px; color: #57606a; font-size: 12px; background: transparent;")
        t_layout.addWidget(self.lbl_contour_step)

        self.chk_sinkholes = QCheckBox("Воронки")
        self.chk_sinkholes.setChecked(True)
        self.chk_sinkholes.setToolTip("Показать автоматически найденные по ЦМР и добавленные воронки")
        self.chk_sinkholes.toggled.connect(self.toggle_sinkholes)
        t_layout.addWidget(self.chk_sinkholes)

        self.lbl_dem_info = QLabel("ЦМР: загрузка...")
        self.lbl_dem_info.setStyleSheet("color: #57606a; font-size: 11px; background: transparent;")
        self.lbl_dem_info.setWordWrap(True)
        t_layout.addWidget(self.lbl_dem_info)

        self.btn_load_dem = QPushButton("Загрузить рельеф (GeoTIFF / OpenTopography)...")
        self.btn_load_dem.setObjectName("SecondaryBtn")
        self.btn_load_dem.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_load_dem.setToolTip("Загрузить новый файл ЦМР (.tif/.tiff), например с OpenTopography (автоматически перепроецируется в WGS84)")
        self.btn_load_dem.clicked.connect(self.load_dem_dialog)
        t_layout.addWidget(self.btn_load_dem)

        panel_layout.addWidget(self.grp_terrain)

        # Hydrogeology Layer (no extra Calculate button: auto-runs on checking rivers;
        # water outlets visible only in Editor mode so viewers do not see extra coordinates/springs)
        self.grp_hydro = QGroupBox("Гидрогеология (базис и сток)")
        self.grp_hydro.setCheckable(True)
        self.grp_hydro.setChecked(True)
        self.grp_hydro.toggled.connect(self.toggle_hydro_sublayers)
        h_layout = QVBoxLayout(self.grp_hydro)
        h_layout.setSpacing(6)

        self.chk_hydro_rivers = QCheckBox("Тальвеги рек (базис)")
        self.chk_hydro_rivers.setChecked(False)
        self.chk_hydro_rivers.setToolTip("При включении рассчитывает и показывает сеть рек (глубочайшая река — жирной линией)")
        self.chk_hydro_rivers.toggled.connect(self.on_toggle_hydro_rivers)
        h_layout.addWidget(self.chk_hydro_rivers)

        self.chk_hydro_ponors = QCheckBox("Поноры (поглощение стока)")
        self.chk_hydro_ponors.setChecked(True)
        self.chk_hydro_ponors.setToolTip("Показать точки поглощения стока (поноры)")
        self.chk_hydro_ponors.toggled.connect(self.toggle_hydro_sublayers)
        h_layout.addWidget(self.chk_hydro_ponors)

        self.chk_hydro_springs = QCheckBox("Выходы подземных вод (источники)")
        self.chk_hydro_springs.setChecked(False)
        self.chk_hydro_springs.setVisible(False)  # Hidden in Viewer mode
        self.chk_hydro_springs.toggled.connect(self.toggle_hydro_sublayers)
        h_layout.addWidget(self.chk_hydro_springs)

        self.lbl_hydro_info = QLabel("Включите галочку, чтобы показать реки и базис.")
        self.lbl_hydro_info.setWordWrap(True)
        self.lbl_hydro_info.setStyleSheet("color: #57606a; font-size: 11px; background: transparent;")
        h_layout.addWidget(self.lbl_hydro_info)

        panel_layout.addWidget(self.grp_hydro)

        # Button to open separate Caves Table window & Save Project button
        tbl_save_row = QHBoxLayout()
        tbl_save_row.setSpacing(6)
        self.btn_open_table = QPushButton("Таблица пещер")
        self.btn_open_table.setObjectName("SecondaryBtn")
        self.btn_open_table.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_table.setToolTip("Открыть таблицу пещер, поноров и выходов ручьёв")
        self.btn_open_table.clicked.connect(self.open_cave_table)
        tbl_save_row.addWidget(self.btn_open_table, 1)

        self.btn_save_project = QPushButton("💾 Сохранить проект")
        self.btn_save_project.setObjectName("PrimaryBtn")
        self.btn_save_project.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_project.setToolTip("Сохранить базу, каталог Excel, названия рек, видимость слоёв и вид камеры")
        self.btn_save_project.clicked.connect(self.save_project)
        tbl_save_row.addWidget(self.btn_save_project, 1)
        panel_layout.addLayout(tbl_save_row)

        self.lbl_project_status = QLabel("")
        self.lbl_project_status.setStyleSheet("color: #1a7f37; font-size: 11px; background: transparent;")
        self.lbl_project_status.setVisible(False)
        panel_layout.addWidget(self.lbl_project_status)

        # Map-click point placement & Exit Editor Mode buttons (visible only in Editor mode)
        self.btn_add_point_map = QPushButton("+ Поставить точку на карте")
        self.btn_add_point_map.setObjectName("PrimaryBtn")
        self.btn_add_point_map.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_point_map.setVisible(False)
        self.btn_add_point_map.clicked.connect(lambda: self.toggle_add_point_mode(not self._adding_point_mode))
        panel_layout.addWidget(self.btn_add_point_map)

        self.btn_exit_editor = QPushButton("🔒 Вернуться в режим просмотра")
        self.btn_exit_editor.setStyleSheet(
            "background-color: #fff8c5; color: #7d4e00; border: 1px solid #d4a72c; "
            "border-radius: 6px; padding: 7px 10px; font-weight: 600;"
        )
        self.btn_exit_editor.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_exit_editor.setVisible(False)
        self.btn_exit_editor.clicked.connect(self.exit_editor_mode)
        panel_layout.addWidget(self.btn_exit_editor)

        # Collapsible Caves Layer Section (supports ~50+ caves comfortably)
        self.caves_section = CollapsibleSection(f"Пещеры массива ({len(self.caves)})", expanded=False)

        self.chk_all_caves = QCheckBox("Все пещеры (вкл/выкл)")
        self.chk_all_caves.setChecked(True)
        self.chk_all_caves.toggled.connect(self.toggle_all_caves)
        self.caves_section.content_layout.addWidget(self.chk_all_caves)

        self.cave_search = QLineEdit()
        self.cave_search.setPlaceholderText("Поиск пещеры...")
        self.cave_search.setClearButtonEnabled(True)
        self.cave_search.textChanged.connect(self.filter_caves)
        self.caves_section.content_layout.addWidget(self.cave_search)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setMaximumHeight(340)
        scroll_area.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        scroll_container = QWidget()
        scroll_container.setStyleSheet("background-color: #ffffff;")
        self.caves_list_layout = QVBoxLayout(scroll_container)
        self.caves_list_layout.setContentsMargins(6, 6, 6, 6)
        self.caves_list_layout.setSpacing(4)

        self.cave_checkboxes = {}
        self._populate_caves_sidebar()
        scroll_area.setWidget(scroll_container)
        self.caves_section.content_layout.addWidget(scroll_area)

        panel_layout.addWidget(self.caves_section)
        panel_layout.addStretch()

        # Hint
        hint = QLabel("Кликните по маркеру входа пещеры в 3D или на плане для просмотра карточки объекта.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #57606a; font-size: 11px;")
        panel_layout.addWidget(hint)

        splitter.addWidget(panel)
        splitter.setSizes([980, 380])

        # Qt eventFilter on plotter.interactor for reliable single & double left-click picking
        self._lmb_down_pos = None
        self._prop_picker = vtk.vtkPropPicker()
        self._world_picker = vtk.vtkCellPicker()
        self._world_picker.SetTolerance(0.005)
        self.plotter.interactor.setMouseTracking(True)
        self.plotter.interactor.installEventFilter(self)
        self.plotter.enable_point_picking(callback=self.on_pick_point, show_message=False, use_picker=True)

    def sample_dem_elevation(self, lon: float, lat: float) -> float:
        """Bilinearly interpolate elevation from the DEM grid at (lon, lat)."""
        if self.elev_grid is None or self.dem_bounds is None:
            return 0.0
        b = self.dem_bounds
        h, w = self.elev_grid.shape

        fx = np.clip((lon - b.left) / (b.right - b.left) * (w - 1), 0.0, w - 1.0)
        fy = np.clip((lat - b.bottom) / (b.top - b.bottom) * (h - 1), 0.0, h - 1.0)

        x0 = int(np.floor(fx))
        y0 = int(np.floor(fy))
        x1 = min(x0 + 1, w - 1)
        y1 = min(y0 + 1, h - 1)
        dx = fx - x0
        dy = fy - y0

        z00 = float(self.elev_grid[y0, x0])
        z10 = float(self.elev_grid[y0, x1])
        z01 = float(self.elev_grid[y1, x0])
        z11 = float(self.elev_grid[y1, x1])

        return (
            z00 * (1.0 - dx) * (1.0 - dy)
            + z10 * dx * (1.0 - dy)
            + z01 * (1.0 - dx) * dy
            + z11 * dx * dy
        )

    def _build_terrain_and_layers(self):
        """Build 3D terrain mesh, contour lines, sinkholes, and surface-anchored caves from self.dem_path."""
        if not os.path.exists(self.dem_path):
            print(f"DEM not found: {self.dem_path}")
            return False

        with rasterio.open(self.dem_path) as src:
            elev_top_down = src.read(1).astype(np.float32)
            nodata = src.nodata
            invalid = ~np.isfinite(elev_top_down)
            if nodata is not None:
                invalid |= (elev_top_down == float(nodata))
            invalid |= (elev_top_down < -1000.0)
            if np.any(invalid):
                valid_vals = elev_top_down[~invalid]
                fill_val = float(np.median(valid_vals)) if valid_vals.size > 0 else 0.0
                elev_top_down[invalid] = fill_val
            # Flip top-to-bottom so row 0 is South (b.bottom) and row H-1 is North (b.top)
            elev = np.flipud(elev_top_down)
            b = src.bounds

        self.elev_grid = elev
        self.dem_bounds = b

        h, w = elev.shape
        x_coords = np.linspace(b.left, b.right, w)
        y_coords = np.linspace(b.bottom, b.top, h)
        grid_x, grid_y = np.meshgrid(x_coords, y_coords)

        self.x0, self.y0 = float(b.left), float(b.bottom)
        mid_lat = 0.5 * (float(b.bottom) + float(b.top))
        lat_rad = np.radians(mid_lat)
        m_per_deg_lon = 111320.0 * np.cos(lat_rad)
        m_per_deg_lat = 110574.0

        x_m = (grid_x - self.x0) * m_per_deg_lon
        y_m = (grid_y - self.y0) * m_per_deg_lat
        z_m = elev.astype(np.float32)

        dx_m = float((b.right - b.left) * m_per_deg_lon / max(w - 1, 1))
        dy_m = float((b.top - b.bottom) * m_per_deg_lat / max(h - 1, 1))
        self.dx_m = dx_m
        self.dy_m = dy_m
        self.dem_width_m = float(x_m[-1, -1])
        self.dem_height_m = float(y_m[-1, -1])

        for attr in ("actor_terrain", "actor_contours_minor", "actor_contours_major"):
            act = getattr(self, attr, None)
            if act is not None:
                self.plotter.remove_actor(act)
                setattr(self, attr, None)
        self.contour_cache = {}
        self._active_contour_box = None
        self.current_contour_step = None

        self.mesh_terrain = pv.StructuredGrid(x_m, y_m, z_m)
        self.mesh_terrain.point_data["Elevation"] = elev.ravel(order='F')
        self.mesh_terrain.point_data["TerrainRGB"] = compute_terrain_colors(elev_top_down, dx_m, dy_m)

        self.actor_terrain = self.plotter.add_mesh(
            self.mesh_terrain,
            scalars="TerrainRGB",
            rgb=True,
            opacity=1.0,
            smooth_shading=True,
            ambient=0.75,
            diffuse=0.30,
            specular=0.04,
            show_scalar_bar=False,
            name="terrain"
        )
        self.actor_terrain.SetVisibility(self.grp_terrain.isChecked() and self.chk_terrain.isChecked())

        if hasattr(self, "lbl_dem_info"):
            self.lbl_dem_info.setText(
                f"ЦМР: {os.path.basename(self.dem_path)} ({w}×{h}, шаг ~{dx_m:.1f}×{dy_m:.1f} м)"
            )

        # Add Caves anchored directly onto the DEM surface so entrances never float
        self.rebuild_caves_layer(render=False)
        self.dem_sinkholes = extract_dem_sinkholes(self.dem_path)
        self.rebuild_sinkholes_layer(render=False)
        return True

    def load_3d_data(self):
        """Initial build of 3D terrain mesh, contour lines, and surface-anchored caves."""
        if not self._build_terrain_and_layers():
            return

        self._initial_fit_done = False
        self._has_saved_camera = self._restore_project_state()
        self.plotter.camera.AddObserver("ModifiedEvent", self._on_camera_modified)

    def load_dem_dialog(self):
        """Load a new GeoTIFF DEM (e.g. from OpenTopography), reprojecting to EPSG:4326 if needed."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Загрузить файл рельефа (GeoTIFF / OpenTopography)",
            os.path.join(self.base_dir, "data", "terrain"),
            "GeoTIFF (*.tif *.tiff)",
        )
        if not path:
            return

        terrain_dir = os.path.join(self.base_dir, "data", "terrain")
        os.makedirs(terrain_dir, exist_ok=True)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            with rasterio.open(path) as src:
                if src.crs is None:
                    raise ValueError("В файле GeoTIFF не задана система координат (CRS).")
                is_4326 = src.crs.to_epsg() == 4326
                if is_4326:
                    dst_path = os.path.join(terrain_dir, os.path.basename(path))
                    if os.path.abspath(path) != os.path.abspath(dst_path):
                        shutil.copy2(path, dst_path)
                else:
                    from rasterio.warp import calculate_default_transform, reproject, Resampling
                    stem = os.path.splitext(os.path.basename(path))[0]
                    dst_path = os.path.join(terrain_dir, f"{stem}_4326.tif")
                    transform, width, height = calculate_default_transform(
                        src.crs, "EPSG:4326", src.width, src.height, *src.bounds
                    )
                    kwargs = src.meta.copy()
                    kwargs.update({
                        "crs": "EPSG:4326",
                        "transform": transform,
                        "width": width,
                        "height": height,
                    })
                    with rasterio.open(dst_path, "w", **kwargs) as dst:
                        reproject(
                            source=rasterio.band(src, 1),
                            destination=rasterio.band(dst, 1),
                            src_transform=src.transform,
                            src_crs=src.crs,
                            dst_transform=transform,
                            dst_crs="EPSG:4326",
                            resampling=Resampling.bilinear,
                        )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Загрузка рельефа", f"Не удалось загрузить GeoTIFF:\n{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.dem_path = dst_path
        self.hydro_data = None
        for attr in ("actor_hydro_main", "actor_hydro_major", "actor_hydro_minor", "actor_hydro_ponors", "actor_hydro_springs"):
            act = getattr(self, attr, None)
            if act is not None:
                self.plotter.remove_actor(act)
                setattr(self, attr, None)

        if self._build_terrain_and_layers():
            if self.chk_hydro_rivers.isChecked() and self.grp_hydro.isChecked():
                self.calculate_hydro_basis()
            self.set_top_view()
            QMessageBox.information(
                self,
                "Рельеф загружен",
                f"Загружен файл: {os.path.basename(self.dem_path)}\n"
                f"Шаг сетки: ~{self.dx_m:.1f} × {self.dy_m:.1f} м\n"
                f"Размер области: {self.dem_width_m / 1000:.2f} × {self.dem_height_m / 1000:.2f} км",
            )

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, '_initial_fit_done', False):
            self._initial_fit_done = True
            if not getattr(self, '_has_saved_camera', False):
                QTimer.singleShot(0, self.set_top_view)
            else:
                QTimer.singleShot(0, self._refresh_after_restore)

    def sample_dem_if_in_bounds(self, lon: float, lat: float):
        """Return interpolated DEM elevation if (lon, lat) lies within DEM bounds, else None."""
        if self.elev_grid is None or self.dem_bounds is None or lon is None or lat is None:
            return None
        b = self.dem_bounds
        if not (b.left <= lon <= b.right and b.bottom <= lat <= b.top):
            return None
        return self.sample_dem_elevation(lon, lat)

    def _populate_caves_sidebar(self):
        prev_checked = {cid: cb.isChecked() for cid, cb in self.cave_checkboxes.items()}
        while self.caves_list_layout.count():
            item = self.caves_list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.cave_checkboxes.clear()
        self.cave_name_buttons = {}
        self.cave_rows.clear()

        cave_count = 0
        for idx, cave in enumerate(self.caves):
            if not self.is_editor_mode and cave.get('admin_only', False):
                continue
            if is_hydro_point(cave):
                continue

            cave_count += 1
            cid = cave['id']
            color = resolve_marker_color(cave, idx)
            if not cave.get('color'):
                cave['color'] = pick_cave_color(idx)

            row_widget = QWidget()
            row_widget.setStyleSheet("background-color: transparent;")
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 1, 0, 1)
            row_layout.setSpacing(4)

            dot = QLabel("●")
            dot.setFixedWidth(14)
            dot.setStyleSheet(f"color: {color}; font-size: 14px; background: transparent;")
            row_layout.addWidget(dot)

            length = cave.get('length')
            depth = cave.get('depth')
            if length is not None and depth is not None:
                label_text = f"{cave['name']} ({length:.0f}/{depth:.0f} м)"
            elif length is not None:
                label_text = f"{cave['name']} ({length:.0f}/— м)"
            elif depth is not None:
                label_text = f"{cave['name']} (—/{depth:.0f} м)"
            else:
                label_text = cave['name']
            cb = QCheckBox("")
            cb.setFixedWidth(20)
            cb.setToolTip("Показать / скрыть пещеру на карте")
            cb.setChecked(prev_checked.get(cid, True))
            cb.toggled.connect(lambda state, c_id=cid: self.toggle_single_cave(c_id, state))
            row_layout.addWidget(cb)

            name_btn = QPushButton(label_text)
            name_btn.setObjectName("CaveItemBtn")
            name_btn.setProperty("active", cid == getattr(self, "_focused_cave_id", None))
            name_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            name_btn.setToolTip("Приблизить карту к пещере")
            name_btn.clicked.connect(lambda _, c_id=cid: self.focus_cave_in_3d(c_id))
            row_layout.addWidget(name_btn, 1)

            info_btn = QPushButton("ℹ")
            info_btn.setFixedWidth(24)
            info_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            info_btn.setToolTip("Открыть карточку пещеры (фото и описание)")
            info_btn.setStyleSheet(
                "QPushButton { background: transparent; border: 1px solid #d0d7de; border-radius: 4px; "
                "color: #0969da; font-weight: bold; padding: 1px; }"
                "QPushButton:hover { background: #ddf4ff; }"
            )
            info_btn.clicked.connect(lambda _, c_id=cid: self.open_cave_card(c_id))
            row_layout.addWidget(info_btn)

            self.caves_list_layout.addWidget(row_widget)
            self.cave_checkboxes[cid] = cb
            self.cave_name_buttons[cid] = name_btn
            self.cave_rows[cid] = (row_widget, cave['name'].lower())

        self.caves_list_layout.addStretch()
        self.caves_section.set_title(f"Пещеры массива ({cave_count})")
        if hasattr(self, 'cave_search'):
            self.filter_caves(self.cave_search.text())

    def rebuild_caves_layer(self, render: bool = True):
        """Rebuild 3D markers, 3D cave surveys, ponors, spring highlights, and sidebar list."""
        for act in self.actor_markers.values():
            self.plotter.remove_actor(act)
        for act in self.actor_caves.values():
            self.plotter.remove_actor(act)
        for act in self.actor_ponors.values():
            self.plotter.remove_actor(act)
        for act in self.actor_springs.values():
            self.plotter.remove_actor(act)
        self.actor_markers.clear()
        self.actor_caves.clear()
        self.actor_ponors.clear()
        self.actor_springs.clear()

        self._populate_caves_sidebar()

        if not hasattr(self, 'x0'):
            return

        lat_rad = np.radians(43.8)
        m_per_deg_lon = 111320.0 * np.cos(lat_rad)
        m_per_deg_lat = 110574.0

        for idx, cave in enumerate(self.caves):
            cid = cave['id']
            lon = cave.get('lon')
            lat = cave.get('lat')
            if lon is None or lat is None:
                cave.pop('_scene_pos', None)
                cave['dem_altitude'] = None
                continue

            cx = (lon - self.x0) * m_per_deg_lon
            cy = (lat - self.y0) * m_per_deg_lat
            dem_z = self.sample_dem_if_in_bounds(lon, lat)
            if dem_z is None:
                # Skip rendering far outside-DEM outliers (e.g. Elbrus 130 km away) so scene bounds stay tight
                cave.pop('_scene_pos', None)
                cave['dem_altitude'] = None
                continue
            cz = dem_z
            cave['dem_altitude'] = dem_z
            cave['_scene_pos'] = (cx, cy, cz)

            visible_role = self.is_editor_mode or not cave.get('admin_only', False)
            is_spring = is_spring_point(cave)
            is_ponor = is_ponor_point(cave)
            color = resolve_marker_color(cave, idx)

            if is_spring:
                spring_vis = visible_role and self.grp_hydro.isChecked() and self.chk_hydro_springs.isChecked()
                cone = pv.Cone(center=(0.0, 0.0, 1.1), direction=(0.0, 0.0, -1.0), height=2.2, radius=1.0)
                spring_actor = self.plotter.add_mesh(cone, color="#0091ea", name=f"spring_{cid}")
                spring_actor.SetPosition(cx, cy, cz)
                spring_actor.SetVisibility(spring_vis)
                self.actor_springs[cid] = spring_actor
                continue

            if is_ponor:
                ponor_vis = visible_role and self.grp_hydro.isChecked() and self.chk_hydro_ponors.isChecked()
                funnel = pv.Cone(
                    center=(0.0, 0.0, 1.0), direction=(0.0, 0.0, -1.0),
                    height=2.0, radius=1.0, resolution=4,
                )
                ponor_actor = self.plotter.add_mesh(funnel, color="#0091ea", name=f"ponor_{cid}")
                ponor_actor.SetPosition(cx, cy, cz)
                ponor_actor.SetVisibility(ponor_vis)
                self.actor_ponors[cid] = ponor_actor
                continue

            visible = visible_role and (self.cave_checkboxes.get(cid).isChecked() if cid in self.cave_checkboxes else True)
            diamond = pv.Sphere(radius=1.0, center=(0.0, 0.0, 0.0), theta_resolution=4, phi_resolution=3)
            marker_actor = self.plotter.add_mesh(diamond, color=color, name=f"marker_{cid}")
            marker_actor.SetPosition(cx, cy, cz)
            marker_actor.SetVisibility(visible)
            self.actor_markers[cid] = marker_actor

            # Render real 3D survey (.lox walls/centerline or .kml segments)
            survey_file = cave.get('survey_file') or ''
            segments = cave.get('survey_segments') or []
            if survey_file.lower().endswith('.lox'):
                lox_mesh = self._build_lox_mesh(survey_file, cx, cy, cz, m_per_deg_lon, m_per_deg_lat)
                if lox_mesh is not None:
                    cave_actor = self.plotter.add_mesh(
                        lox_mesh, color=color, opacity=0.95, smooth_shading=True, name=f"cave_{cid}"
                    )
                    cave_actor.SetVisibility(visible)
                    self.actor_caves[cid] = cave_actor
            elif segments:
                line_meshes = []
                for seg in segments:
                    if len(seg) < 2:
                        continue
                    pts = []
                    for s_lon, s_lat, s_z in seg:
                        sx = (s_lon - self.x0) * m_per_deg_lon
                        sy = (s_lat - self.y0) * m_per_deg_lat
                        sz = s_z if s_z is not None else cz
                        pts.append([sx, sy, sz])
                    if len(pts) >= 2:
                        line_meshes.append(pv.lines_from_points(np.array(pts, dtype=np.float32)))
                if line_meshes:
                    combined = line_meshes[0] if len(line_meshes) == 1 else pv.merge(line_meshes)
                    tube = combined.tube(radius=6)
                    cave_actor = self.plotter.add_mesh(tube, color=color, opacity=0.95, name=f"cave_{cid}")
                    cave_actor.SetVisibility(visible)
                    self.actor_caves[cid] = cave_actor
            elif cave.get('has_survey') and cave.get('depth'):
                n_pts = 40
                rng = np.random.default_rng(abs(hash(cid)) % 10000)
                dx = np.cumsum(rng.uniform(-15, 25, n_pts))
                dy = np.cumsum(rng.uniform(5, 35, n_pts))
                dz = np.linspace(0, -float(cave['depth']), n_pts)
                pts = np.column_stack([cx + dx, cy + dy, cz + dz])
                tube = pv.lines_from_points(pts).tube(radius=18)
                cave_actor = self.plotter.add_mesh(tube, color=color, opacity=0.95, name=f"cave_{cid}")
                cave_actor.SetVisibility(visible)
                self.actor_caves[cid] = cave_actor

        if render:
            self._update_marker_scales()
            self.plotter.render()

    def _build_lox_mesh(self, survey_file: str, cx: float, cy: float, cz: float,
                        m_per_deg_lon: float, m_per_deg_lat: float):
        """Load a Therion .lox file and return a PyVista PolyData (3D walls or centerline)."""
        full_path = survey_file if os.path.isabs(survey_file) else os.path.join(self.base_dir, survey_file)
        parsed = parse_lox_file(full_path)
        if not parsed:
            return None

        rx, ry, rz = parsed["ref_xyz"]
        # Always anchor .lox entrance (ref_xyz) to the table's entrance coordinates (cx, cy, cz)
        anchor_x, anchor_y = cx, cy

        scraps = parsed.get("scraps") or []
        if scraps:
            pts_parts = []
            faces_parts = []
            offset = 0
            for s_pts, s_tris in scraps:
                if not s_pts or not s_tris:
                    continue
                arr = np.array(s_pts, dtype=np.float32)
                arr[:, 0] = (arr[:, 0] - rx) + anchor_x
                arr[:, 1] = (arr[:, 1] - ry) + anchor_y
                arr[:, 2] = (arr[:, 2] - rz) + cz
                pts_parts.append(arr)

                tri_arr = np.array(s_tris, dtype=np.int64) + offset
                col3 = np.full((len(tri_arr), 1), 3, dtype=np.int64)
                faces_parts.append(np.hstack([col3, tri_arr]).ravel())
                offset += len(arr)

            if pts_parts:
                return pv.PolyData(np.vstack(pts_parts), faces=np.concatenate(faces_parts))

        edges = parsed.get("edges") or []
        if edges:
            pts = []
            lines = []
            for idx, (p0, p1) in enumerate(edges):
                pts.append([(p0[0] - rx) + anchor_x, (p0[1] - ry) + anchor_y, (p0[2] - rz) + cz])
                pts.append([(p1[0] - rx) + anchor_x, (p1[1] - ry) + anchor_y, (p1[2] - rz) + cz])
                lines.extend([2, 2 * idx, 2 * idx + 1])
            line_pd = pv.PolyData(np.array(pts, dtype=np.float32), lines=np.array(lines, dtype=np.int64))
            try:
                tube_pd = line_pd.tube(radius=4.5)
                if tube_pd is not None and tube_pd.n_points > 0:
                    return tube_pd
            except Exception:
                pass
            return line_pd

        return None

    def _sync_from_catalog_if_newer(self, on_startup: bool = False) -> bool:
        """Auto-reload edits from data/caves_catalog.xlsx if it is newer than the loaded DB."""
        if not os.path.exists(self.catalog_path):
            return False
        try:
            xlsx_mtime = os.path.getmtime(self.catalog_path)
            if on_startup:
                db_mtime = os.path.getmtime(self.db_path) if os.path.exists(self.db_path) else 0.0
                is_newer = xlsx_mtime > (db_mtime + 0.5)
            else:
                is_newer = xlsx_mtime > (self._last_catalog_mtime + 0.5)
            if not is_newer:
                return False

            if not on_startup and self.table_window is not None and self.table_window._dirty:
                ans = QMessageBox.question(
                    self,
                    "Обновление каталога Excel",
                    "Файл data/caves_catalog.xlsx был изменён на диске.\n"
                    "Загрузить правки из Excel (несохранённые правки в окне таблицы будут заменены)?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if ans != QMessageBox.StandardButton.Yes:
                    return False

            synced, upd, add = sync_from_catalog_excel(self.caves, self.catalog_path)
            self._last_catalog_mtime = xlsx_mtime
            if upd == 0 and add == 0 and len(synced) == len(self.caves):
                return False
            self.caves = synced
            save_caves_db(self.db_path, self.caves)
            return True
        except Exception as exc:
            print(f"Catalog Excel sync warning: {exc}")
            return False

    def reload_from_catalog_excel(self):
        """Force reload from data/caves_catalog.xlsx, save JSON DB, and refresh 3D & table."""
        if not os.path.exists(self.catalog_path):
            QMessageBox.information(self, "Каталог Excel", "Файл data/caves_catalog.xlsx не найден.")
            return
        if self.table_window is not None and self.table_window._dirty:
            ans = QMessageBox.question(
                self,
                "Загрузить из Excel",
                "В окне таблицы есть несохранённые правки. Перезаписать их данными из data/caves_catalog.xlsx?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        try:
            synced, upd, add = sync_from_catalog_excel(self.caves, self.catalog_path)
            self.caves = synced
            save_caves_db(self.db_path, self.caves)
            self._last_catalog_mtime = os.path.getmtime(self.catalog_path)
            self.rebuild_caves_layer()
            if self.table_window is not None:
                self.table_window.set_caves(self.caves)
                self.table_window.lbl_status.setText(
                    f"Загружено из Excel: всего {len(self.caves)} (обновлено {upd}, добавлено {add})."
                )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка синхронизации Excel", f"Не удалось прочитать каталог:\n{exc}")

    def open_cave_table(self):
        """Open (or raise) the separate non-modal Caves Table window."""
        if self._sync_from_catalog_if_newer(on_startup=False):
            self.rebuild_caves_layer()

        if self.table_window is None:
            self.table_window = CaveTableWindow(
                self.caves,
                dem_sampler=self.sample_dem_if_in_bounds,
                parent=self,
            )
            self.table_window.caves_saved.connect(self.on_caves_saved)
            self.table_window.caves_deleted.connect(self.on_caves_deleted)
            self.table_window.sinkholes_added.connect(self.on_sinkholes_added)
            self.table_window.cave_selected.connect(self.highlight_cave_in_3d)
            self.table_window.focus_cave_requested.connect(self.focus_cave_in_3d)
            self.table_window.editor_mode_changed.connect(self.on_editor_mode_changed)
            self.table_window.add_point_on_map_requested.connect(lambda: self.toggle_add_point_mode(True))
            self.table_window.sync_excel_requested.connect(self.reload_from_catalog_excel)
        else:
            if not self.table_window._dirty:
                self.table_window.set_caves(self.caves)
        self.table_window.show()
        self.table_window.raise_()
        self.table_window.activateWindow()

    def exit_editor_mode(self):
        """Return to safe Viewer mode from either the main panel or table."""
        if self.table_window is not None and self.table_window.is_editor_mode():
            if not self.table_window._confirm_discard_or_save_before_view():
                return
            self.table_window.set_editor_mode_external(False)
        else:
            self.on_editor_mode_changed(False)

    def on_editor_mode_changed(self, enabled: bool):
        """Sync main window visibility (springs, admin-only items, map-click button) with Editor mode."""
        self.is_editor_mode = enabled
        self.chk_hydro_springs.setVisible(enabled)
        self.btn_add_point_map.setVisible(enabled)
        self.btn_exit_editor.setVisible(enabled)
        if not enabled and self._adding_point_mode:
            self.toggle_add_point_mode(False)
        self.rebuild_caves_layer()
        self.toggle_hydro_sublayers()

    def toggle_add_point_mode(self, active: bool):
        """Arm/disarm clicking on the map to add a new cave or water outlet."""
        self._adding_point_mode = bool(active)
        if self._adding_point_mode:
            self.plotter.interactor.setCursor(Qt.CursorShape.CrossCursor)
            self.btn_add_point_map.setText("Отмена: кликните по карте (Esc)")
            self.activateWindow()
            self.raise_()
        else:
            if getattr(self, "btn_pan_hand", None) and self.btn_pan_hand.isChecked():
                self.plotter.interactor.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.plotter.interactor.unsetCursor()
            self.btn_add_point_map.setText("+ Поставить точку на карте")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._adding_point_mode:
            self.toggle_add_point_mode(False)
            return
        super().keyPressEvent(event)

    def on_sinkholes_added(self, new_sinkholes: list[dict]):
        """Append points marked as Воронка into data/sinkholes.json and refresh the sinkholes layer."""
        existing_keys = {
            (
                (s.get("name") or "").strip().lower(),
                round(float(s.get("lat") or 0.0), 5),
                round(float(s.get("lon") or 0.0), 5),
            )
            for s in self.manual_sinkholes
        }
        added = 0
        for s in new_sinkholes:
            lat = s.get("lat")
            lon = s.get("lon")
            if lat is None or lon is None:
                continue
            key = ((s.get("name") or "").strip().lower(), round(float(lat), 5), round(float(lon), 5))
            if key in existing_keys:
                continue
            existing_keys.add(key)
            self.manual_sinkholes.append({
                "name": s.get("name", "Воронка"),
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
                "radius_m": 18.0,
                "source": "manual",
            })
            added += 1
        if added > 0:
            save_sinkholes(self.sinkholes_path, self.manual_sinkholes)
        self.rebuild_sinkholes_layer()

    def rebuild_sinkholes_layer(self, render: bool = True):
        """Render DEM-extracted and manually added sinkholes as terrain-draped circle polylines."""
        if not hasattr(self, "x0"):
            return
        if self.actor_sinkholes is not None:
            self.plotter.remove_actor(self.actor_sinkholes)
            self.actor_sinkholes = None

        lat_rad = np.radians(43.8)
        m_per_deg_lon = 111320.0 * np.cos(lat_rad)
        m_per_deg_lat = 110574.0

        angles = np.linspace(0.0, 2.0 * np.pi, 25)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        polylines = []
        for src_list in (self.dem_sinkholes, self.manual_sinkholes):
            for s in src_list:
                lon = s.get("lon")
                lat = s.get("lat")
                if lon is None or lat is None:
                    continue
                if self.sample_dem_if_in_bounds(lon, lat) is None:
                    continue
                cx = (lon - self.x0) * m_per_deg_lon
                cy = (lat - self.y0) * m_per_deg_lat
                r_m = float(s.get("radius_m") or 20.0)
                vx_arr = cx + r_m * cos_a
                vy_arr = cy + r_m * sin_a
                pts = []
                for vx, vy in zip(vx_arr, vy_arr):
                    v_lon = self.x0 + vx / m_per_deg_lon
                    v_lat = self.y0 + vy / m_per_deg_lat
                    vz = self.sample_dem_elevation(v_lon, v_lat) + 6.0
                    pts.append([vx, vy, vz])
                polylines.append(np.array(pts, dtype=np.float32))

        sink_pd = self._lines_to_polydata(polylines)
        if sink_pd is not None:
            vis = self.grp_terrain.isChecked() and self.chk_sinkholes.isChecked()
            self.actor_sinkholes = self.plotter.add_mesh(
                sink_pd,
                color="#5d4037",
                line_width=2.0,
                opacity=0.92,
                lighting=False,
                pickable=False,
                name="sinkholes_layer",
            )
            self.actor_sinkholes.SetVisibility(vis)
        if render:
            self.plotter.render()

    def toggle_sinkholes(self, state):
        if self.actor_sinkholes is not None:
            self.actor_sinkholes.SetVisibility(bool(state) and self.grp_terrain.isChecked())
            self.plotter.render()

    def on_caves_deleted(self, deleted_names: list[str]):
        """Remove deleted waypoints from the source Garmin .gdb file."""
        if not deleted_names or not os.path.exists(self.gdb_path):
            return
        try:
            removed = remove_waypoints_from_gdb(self.gdb_path, set(deleted_names))
            if removed > 0 and self.table_window is not None:
                self.table_window.lbl_status.setText(
                    f"Удалено из .gdb: {removed} точек. Реестр и 3D-сцена обновлены."
                )
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Ошибка обновления .gdb",
                f"Записи удалены из реестра, но не удалось обновить файл .gdb:\n{exc}",
            )

    def open_cave_card(self, cave_id: str):
        """Open CaveInfoDialog for the given cave/ponor/spring ID."""
        target = next((c for c in self.caves if c.get('id') == cave_id), None)
        if target is None:
            return
        if self.table_window is not None and self.table_window.isVisible():
            self.table_window.select_cave_by_id(cave_id)
        dlg = CaveInfoDialog(target, self)
        dlg.exec()
        if dlg.photo_changed or dlg.asset_changed:
            self._persist_caves()
            if self.table_window is not None and not self.table_window._dirty:
                self.table_window.set_caves(self.caves)

    def save_project(self):
        """Persist caves DB, Excel catalog, river names, layer visibility, and camera view."""
        if self.table_window is not None and self.table_window._dirty:
            self.table_window._save_changes()
        else:
            self._persist_caves()
        save_river_names(self.river_names_path, self.river_names)

        cam = self.plotter.camera
        hidden_caves = [cid for cid, cb in self.cave_checkboxes.items() if not cb.isChecked()]
        try:
            dem_rel = os.path.relpath(self.dem_path, self.base_dir)
            if dem_rel.startswith(".."):
                dem_rel = self.dem_path
        except ValueError:
            dem_rel = self.dem_path

        state = {
            "dem_path": dem_rel,
            "terrain_checked": self.grp_terrain.isChecked(),
            "terrain_surface_checked": self.chk_terrain.isChecked(),
            "contours_checked": self.chk_contours.isChecked(),
            "sinkholes_checked": self.chk_sinkholes.isChecked(),
            "hydro_checked": self.grp_hydro.isChecked(),
            "hydro_rivers_checked": self.chk_hydro_rivers.isChecked(),
            "hydro_ponors_checked": self.chk_hydro_ponors.isChecked(),
            "hydro_springs_checked": self.chk_hydro_springs.isChecked(),
            "hidden_caves": hidden_caves,
            "camera": {
                "parallel_projection": bool(cam.parallel_projection),
                "focal_point": [float(v) for v in cam.focal_point],
                "position": [float(v) for v in cam.position],
                "up": [float(v) for v in cam.up],
                "parallel_scale": float(cam.parallel_scale),
                "pan_mode": bool(getattr(self, "btn_pan_hand", None) and self.btn_pan_hand.isChecked()),
            },
        }
        os.makedirs(os.path.dirname(self.project_state_path), exist_ok=True)
        with open(self.project_state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        self.lbl_project_status.setText(f"✓ Проект сохранён ({now_str})")
        self.lbl_project_status.setVisible(True)

    def _restore_project_state(self) -> bool:
        """Restore saved layer visibility, hidden caves, and camera position. Returns True if camera restored."""
        if not os.path.exists(self.project_state_path):
            return False
        try:
            with open(self.project_state_path, "r", encoding="utf-8") as f:
                st = json.load(f)
        except Exception:
            return False

        self.grp_terrain.setChecked(bool(st.get("terrain_checked", True)))
        self.chk_terrain.setChecked(bool(st.get("terrain_surface_checked", True)))
        self.chk_contours.setChecked(bool(st.get("contours_checked", True)))
        self.chk_sinkholes.setChecked(bool(st.get("sinkholes_checked", True)))
        self.grp_hydro.setChecked(bool(st.get("hydro_checked", True)))
        self.chk_hydro_ponors.setChecked(bool(st.get("hydro_ponors_checked", True)))
        if st.get("hydro_rivers_checked", False):
            self.chk_hydro_rivers.setChecked(True)

        hidden_set = set(st.get("hidden_caves") or [])
        if hidden_set:
            for cid, cb in self.cave_checkboxes.items():
                if cid in hidden_set:
                    cb.setChecked(False)

        cam_st = st.get("camera")
        if isinstance(cam_st, dict) and "focal_point" in cam_st and "position" in cam_st:
            cam = self.plotter.camera
            if cam_st.get("parallel_projection", True):
                self.plotter.enable_parallel_projection()
            else:
                self.plotter.disable_parallel_projection()
            cam.focal_point = tuple(cam_st["focal_point"])
            cam.position = tuple(cam_st["position"])
            if "up" in cam_st:
                cam.up = tuple(cam_st["up"])
            if "parallel_scale" in cam_st:
                cam.parallel_scale = float(cam_st["parallel_scale"])
            self.plotter.reset_camera_clipping_range()
            self.set_pan_mode(bool(cam_st.get("pan_mode", True)))
            return True
        return False

    def _refresh_after_restore(self):
        self.update_adaptive_contours()
        self._update_marker_scales()
        self.plotter.render()

    def _persist_caves(self):
        """Export Excel catalog (with lock warning) and save JSON DB afterwards."""
        excel_ok = False
        try:
            export_catalog_excel(self.catalog_path, self.caves, self.base_dir)
            excel_ok = True
        except PermissionError:
            QMessageBox.warning(
                self,
                "Excel файл занят",
                "База программы сохранена, но файл data/caves_catalog.xlsx сейчас открыт в Excel.\n"
                "Закройте его в Excel и нажмите «Выгрузить в Excel» (или пересохраните), "
                "чтобы не потерять синхронизацию.",
            )
        except Exception as exc:
            print(f"Excel export warning: {exc}")

        # Save JSON after Excel export so JSON mtime >= Excel mtime during in-app saves
        save_caves_db(self.db_path, self.caves)
        if excel_ok and os.path.exists(self.catalog_path):
            self._last_catalog_mtime = os.path.getmtime(self.catalog_path)

    def on_caves_saved(self, updated_caves: list[dict]):
        """Persist updated caves to Excel catalog and JSON, and refresh 3D scene and table."""
        self.caves = updated_caves
        self._persist_caves()

        self.rebuild_caves_layer()
        if self.table_window is not None:
            self.table_window.set_caves(self.caves)

    def highlight_cave_in_3d(self, cave_id: str):
        """Highlight (activate) the selected cave/ponor/spring on the map with a bright halo."""
        self._highlighted_cave_id = cave_id
        self._focused_cave_id = cave_id
        for cid, btn in getattr(self, "cave_name_buttons", {}).items():
            is_active = (cid == cave_id)
            btn.setProperty("active", is_active)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        target = next((c for c in self.caves if c.get('id') == cave_id), None)
        if not target or '_scene_pos' not in target:
            if self.actor_highlight is not None:
                self.actor_highlight.SetVisibility(False)
                self.plotter.render()
            return

        cx, cy, cz = target['_scene_pos']
        if self.actor_highlight is None:
            ring = pv.Disc(center=(0.0, 0.0, 0.0), inner=1.5, outer=2.3, normal=(0.0, 0.0, 1.0), r_res=1, c_res=32)
            self.actor_highlight = self.plotter.add_mesh(
                ring, color="#ffab00", lighting=False, pickable=False, name="active_highlight"
            )
        self.actor_highlight.SetPosition(cx, cy, cz + 4.0)
        self.actor_highlight.SetVisibility(True)
        self._update_marker_scales()
        self.plotter.render()

    def focus_cave_in_3d(self, cave_id: str):
        """Center and zoom the 3D/2D camera onto the requested cave, ponor, or water outlet."""
        target = next((c for c in self.caves if c.get('id') == cave_id), None)
        if not target or '_scene_pos' not in target:
            return
        self.highlight_cave_in_3d(cave_id)
        if cave_id in self.cave_checkboxes and not self.cave_checkboxes[cave_id].isChecked():
            self.cave_checkboxes[cave_id].setChecked(True)
        if is_ponor_point(target):
            self.grp_hydro.setChecked(True)
            self.chk_hydro_ponors.setChecked(True)
        elif is_spring_point(target) and self.is_editor_mode:
            self.grp_hydro.setChecked(True)
            self.chk_hydro_springs.setChecked(True)
        cx, cy, cz = target['_scene_pos']
        cam = self.plotter.camera
        cam.focal_point = (cx, cy, cz)
        if cam.parallel_projection:
            cam.parallel_scale = 500.0
            cam.position = (cx, cy, cz + 15000.0)
            cam.up = (0.0, 1.0, 0.0)
        else:
            cam.position = (cx - 500.0, cy - 1100.0, cz + 850.0)
            cam.up = (0.0, 0.0, 1.0)
        self.plotter.reset_camera_clipping_range()
        self.update_adaptive_contours()
        self._update_marker_scales()
        self.plotter.render()

    def _update_marker_scales(self):
        """Scale entrance markers dynamically with zoom so exact points are clear up close."""
        if not hasattr(self, "plotter"):
            return
        span_m = self.get_visible_span_m()
        cave_scale = float(np.clip(span_m * 0.0032, 3.5, 50.0))
        hydro_scale = float(np.clip(span_m * 0.0038, 4.5, 58.0))
        hl_id = getattr(self, "_highlighted_cave_id", None)
        for cid, act in self.actor_markers.items():
            s = cave_scale * 1.45 if cid == hl_id else cave_scale
            act.SetScale(s, s, s)
        for cid, act in self.actor_ponors.items():
            s = hydro_scale * 1.45 if cid == hl_id else hydro_scale
            act.SetScale(s, s, s)
        for cid, act in self.actor_springs.items():
            s = hydro_scale * 1.45 if cid == hl_id else hydro_scale
            act.SetScale(s, s, s)
        if getattr(self, "actor_highlight", None) is not None:
            hs = cave_scale * 1.25
            self.actor_highlight.SetScale(hs, hs, 1.0)

    def _on_camera_modified(self, caller=None, event=None):
        """Debounce adaptive contour recalculation and update marker scale after zoom/pan/rotate."""
        self._update_marker_scales()
        if self.grp_terrain.isChecked() and self.chk_contours.isChecked():
            self._lod_timer.start()

    def get_visible_span_m(self) -> float:
        """Estimate visible terrain span (meters) for adaptive contour LOD."""
        cam = self.plotter.camera
        win_w, win_h = self.plotter.window_size
        aspect = max(win_w, 1) / max(win_h, 1)
        if cam.parallel_projection:
            return 2.0 * float(cam.parallel_scale) * min(aspect, 1.5)
        dist = float(np.linalg.norm(np.array(cam.position) - np.array(cam.focal_point)))
        fov_rad = np.radians(float(cam.view_angle))
        return 2.0 * dist * float(np.tan(fov_rad / 2.0)) * min(aspect, 1.5)

    @staticmethod
    def _target_step_for_span(span_m: float) -> int:
        if span_m >= 16500.0:
            return 100
        if span_m >= 7500.0:
            return 50
        if span_m >= 3200.0:
            return 25
        if span_m >= 1400.0:
            return 10
        return 5

    def update_adaptive_contours(self):
        """Update contour interval dynamically based on current camera zoom."""
        if (
            self.mesh_terrain is None
            or self.elev_grid is None
            or not self.grp_terrain.isChecked()
            or not self.chk_contours.isChecked()
        ):
            return

        span_m = self.get_visible_span_m()
        step = self._target_step_for_span(span_m)
        fx, fy, _ = self.plotter.camera.focal_point
        fx = float(np.clip(fx, 0.0, self.dem_width_m))
        fy = float(np.clip(fy, 0.0, self.dem_height_m))

        if step in (100, 50, 25):
            if step == self.current_contour_step and self._active_contour_box is None:
                return
            self._active_contour_box = None
            self.build_contours(step, subset_grid=None)
        else:
            half_w = 2600.0 if step == 10 else 1500.0
            if (
                step == self.current_contour_step
                and self._active_contour_box is not None
            ):
                x0_b, x1_b, y0_b, y1_b = self._active_contour_box
                # Reuse local contours while camera focal point stays inside safe core
                margin_x = (x1_b - x0_b) * 0.22
                margin_y = (y1_b - y0_b) * 0.22
                in_x = (fx >= x0_b + margin_x or x0_b <= 1.0) and (fx <= x1_b - margin_x or x1_b >= self.dem_width_m - 1.0)
                in_y = (fy >= y0_b + margin_y or y0_b <= 1.0) and (fy <= y1_b - margin_y or y1_b >= self.dem_height_m - 1.0)
                if in_x and in_y:
                    return

            h, w = self.elev_grid.shape
            x_lo = max(0.0, fx - half_w)
            x_hi = min(self.dem_width_m, fx + half_w)
            y_lo = max(0.0, fy - half_w)
            y_hi = min(self.dem_height_m, fy + half_w)

            j_min = max(0, int(np.floor(x_lo / self.dx_m)))
            j_max = min(w - 1, int(np.ceil(x_hi / self.dx_m)))
            i_min = max(0, int(np.floor(y_lo / self.dy_m)))
            i_max = min(h - 1, int(np.ceil(y_hi / self.dy_m)))

            if j_max - j_min < 2:
                j_min = max(0, j_min - 1)
                j_max = min(w - 1, j_max + 1)
            if i_max - i_min < 2:
                i_min = max(0, i_min - 1)
                i_max = min(h - 1, i_max + 1)

            sub_grid = self.mesh_terrain.extract_subset((i_min, i_max, j_min, j_max, 0, 0))
            self._active_contour_box = (j_min * self.dx_m, j_max * self.dx_m, i_min * self.dy_m, i_max * self.dy_m)
            self.build_contours(step, subset_grid=sub_grid)

        self.current_contour_step = step
        self.lbl_contour_step.setText(f"Текущий шаг: {step} м (утолщ. {step * 5} м)")
        self.plotter.render()

    def build_contours(self, step: int, subset_grid=None):
        """Build (or reuse cached) minor & major (5x step) contour lines."""
        if self.mesh_terrain is None or self.elev_grid is None:
            return

        if self.actor_contours_minor is not None:
            self.plotter.remove_actor(self.actor_contours_minor)
            self.actor_contours_minor = None
        if self.actor_contours_major is not None:
            self.plotter.remove_actor(self.actor_contours_major)
            self.actor_contours_major = None

        use_cache = (subset_grid is None)
        if not use_cache or step not in self.contour_cache:
            target_grid = subset_grid if subset_grid is not None else self.mesh_terrain
            elev_vals = target_grid.point_data["Elevation"]
            z_min = float(np.nanmin(elev_vals))
            z_max = float(np.nanmax(elev_vals))
            major_step = step * 5

            minor_start = np.ceil(z_min / step) * step
            major_start = np.ceil(z_min / major_step) * major_step

            minor_levels = np.arange(minor_start, z_max, float(step))
            major_levels = np.arange(major_start, z_max, float(major_step))
            minor_only = np.setdiff1d(np.round(minor_levels, 1), np.round(major_levels, 1))

            minor_mesh = None
            if len(minor_only) > 0:
                m = target_grid.contour(isosurfaces=minor_only, scalars="Elevation")
                if m.n_points > 0:
                    m.points[:, 2] += 1.5
                    minor_mesh = m

            major_mesh = None
            if len(major_levels) > 0:
                M = target_grid.contour(isosurfaces=major_levels, scalars="Elevation")
                if M.n_points > 0:
                    M.points[:, 2] += 2.5
                    major_mesh = M

            if use_cache:
                self.contour_cache[step] = (minor_mesh, major_mesh)
        else:
            minor_mesh, major_mesh = self.contour_cache[step]

        visible = self.grp_terrain.isChecked() and self.chk_contours.isChecked()

        if minor_mesh is not None:
            self.actor_contours_minor = self.plotter.add_mesh(
                minor_mesh,
                color="#9c6434",
                line_width=1.0,
                opacity=0.65,
                lighting=False,
                name="contours_minor"
            )
            self.actor_contours_minor.SetVisibility(visible)

        if major_mesh is not None:
            self.actor_contours_major = self.plotter.add_mesh(
                major_mesh,
                color="#5a2e0b",
                line_width=2.0,
                opacity=0.90,
                lighting=False,
                name="contours_major"
            )
            self.actor_contours_major.SetVisibility(visible)

    def set_pan_mode(self, enabled: bool):
        """Toggle left-mouse-button map panning (hand tool) vs 3D orbit rotation."""
        enabled = bool(enabled)
        if hasattr(self, "btn_pan_hand"):
            self.btn_pan_hand.blockSignals(True)
            self.btn_pan_hand.setChecked(enabled)
            self.btn_pan_hand.blockSignals(False)
        if enabled and hasattr(self, "btn_arrow_select"):
            self.btn_arrow_select.blockSignals(True)
            self.btn_arrow_select.setChecked(False)
            self.btn_arrow_select.blockSignals(False)
        if enabled:
            self.plotter.enable_custom_trackball_style(
                left="pan",
                shift_left="rotate",
                control_left="spin",
                middle="pan",
                right="dolly",
            )
            if not self._adding_point_mode:
                self.plotter.interactor.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.plotter.enable_trackball_style()
            if not self._adding_point_mode:
                self.plotter.interactor.unsetCursor()

    def set_arrow_mode(self, enabled: bool):
        """Toggle Arrow selection mode (double-click marker opens cave card)."""
        enabled = bool(enabled)
        if hasattr(self, "btn_arrow_select"):
            self.btn_arrow_select.blockSignals(True)
            self.btn_arrow_select.setChecked(enabled)
            self.btn_arrow_select.blockSignals(False)
        if enabled:
            if hasattr(self, "btn_pan_hand"):
                self.btn_pan_hand.blockSignals(True)
                self.btn_pan_hand.setChecked(False)
                self.btn_pan_hand.blockSignals(False)
            self.plotter.enable_trackball_style()
            if not self._adding_point_mode:
                self.plotter.interactor.setCursor(Qt.CursorShape.ArrowCursor)
        else:
            if not self._adding_point_mode and not (hasattr(self, "btn_pan_hand") and self.btn_pan_hand.isChecked()):
                self.plotter.interactor.unsetCursor()

    def set_top_view(self):
        """Snap camera to an instant top-down orthographic plan view filling the viewport (North UP)."""
        self.plotter.enable_parallel_projection()
        self.plotter.view_xy()
        if self.mesh_terrain is not None:
            b = self.mesh_terrain.bounds
            self.plotter.reset_camera(bounds=b)
            cx = 0.5 * (b[0] + b[1])
            cy = 0.5 * (b[2] + b[3])
            cz = 0.5 * (b[4] + b[5])
            win_w, win_h = self.plotter.window_size
            aspect = max(win_w, 1) / max(win_h, 1)
            half_w = 0.5 * (b[1] - b[0])
            half_h = 0.5 * (b[3] - b[2])
            self.plotter.camera.focal_point = (cx, cy, cz)
            self.plotter.camera.position = (cx, cy, cz + 35000.0)
            self.plotter.camera.parallel_scale = max(half_h, half_w / aspect) * 1.02
            self.plotter.reset_camera_clipping_range()
        else:
            self.plotter.reset_camera()
        self.plotter.camera.up = (0.0, 1.0, 0.0)
        self.plotter.camera.roll = 0.0
        self.set_pan_mode(True)
        self.update_adaptive_contours()
        self._update_marker_scales()
        self.plotter.render()

    def set_section_z_view(self):
        """Snap camera to an orthographic horizontal side/profile view (Z axis vertical)."""
        cam = self.plotter.camera
        was_parallel = bool(cam.parallel_projection)
        prev_scale = float(cam.parallel_scale)
        fx, fy, fz = cam.focal_point
        px, py, pz = cam.position

        if not was_parallel:
            import math
            dist_3d = math.sqrt((px - fx) ** 2 + (py - fy) ** 2 + (pz - fz) ** 2)
            half_angle = math.radians(max(1.0, float(cam.view_angle)) * 0.5)
            prev_scale = max(50.0, dist_3d * math.tan(half_angle))

        if self.mesh_terrain is not None:
            b = self.mesh_terrain.bounds
            if not (b[0] - 5000.0 <= fx <= b[1] + 5000.0 and b[2] - 5000.0 <= fy <= b[3] + 5000.0):
                fx = 0.5 * (b[0] + b[1])
                fy = 0.5 * (b[2] + b[3])
                fz = 0.5 * (b[4] + b[5])

        self.plotter.enable_parallel_projection()
        self.plotter.view_xz()
        cam.focal_point = (fx, fy, fz)
        cam.position = (fx, fy - 35000.0, fz)
        cam.up = (0.0, 0.0, 1.0)
        if prev_scale > 0:
            cam.parallel_scale = prev_scale
        self.plotter.reset_camera_clipping_range()
        self.set_pan_mode(True)
        self.update_adaptive_contours()
        self._update_marker_scales()
        self.plotter.render()

    def set_3d_view(self):
        """Switch to a 3D perspective overview looking from South-Southwest toward North."""
        self.plotter.disable_parallel_projection()
        if self.mesh_terrain is not None:
            self.plotter.reset_camera(bounds=self.mesh_terrain.bounds)
        else:
            self.plotter.reset_camera()
        cx = self.dem_width_m * 0.5 if self.dem_width_m > 0 else 6000.0
        cy = self.dem_height_m * 0.5 if self.dem_height_m > 0 else 7700.0
        cz = 2000.0
        self.plotter.camera.focal_point = (cx, cy, cz)
        self.plotter.camera.position = (cx - 5000.0, cy - 21000.0, cz + 17000.0)
        self.plotter.camera.up = (0.0, 0.0, 1.0)
        self.plotter.reset_camera_clipping_range()
        self.set_pan_mode(False)
        self.update_adaptive_contours()
        self._update_marker_scales()
        self.plotter.render()

    def toggle_all_terrain(self, state):
        """Master toggle for all terrain-related layers (surface + contours)."""
        if self.actor_terrain:
            self.actor_terrain.SetVisibility(bool(state) and self.chk_terrain.isChecked())
        if state and self.chk_contours.isChecked():
            self.update_adaptive_contours()
        show_contours = bool(state) and self.chk_contours.isChecked()
        if self.actor_contours_minor:
            self.actor_contours_minor.SetVisibility(show_contours)
        if self.actor_contours_major:
            self.actor_contours_major.SetVisibility(show_contours)
        if self.actor_sinkholes is not None:
            self.actor_sinkholes.SetVisibility(bool(state) and self.chk_sinkholes.isChecked())
        self.plotter.render()

    def toggle_terrain(self, state):
        if self.actor_terrain:
            self.actor_terrain.SetVisibility(bool(state) and self.grp_terrain.isChecked())
            self.plotter.render()

    def toggle_contours(self, state):
        show_contours = bool(state) and self.grp_terrain.isChecked()
        if show_contours:
            self.update_adaptive_contours()
        if self.actor_contours_minor:
            self.actor_contours_minor.SetVisibility(show_contours)
        if self.actor_contours_major:
            self.actor_contours_major.SetVisibility(show_contours)
        if self.actor_sinkholes is not None:
            self.actor_sinkholes.SetVisibility(bool(state) and self.chk_sinkholes.isChecked())
        self.plotter.render()

    def change_terrain_opacity(self, val):
        if self.actor_terrain:
            self.actor_terrain.GetProperty().SetOpacity(val / 100.0)
            self.plotter.render()

    @staticmethod
    def _lines_to_polydata(lines_list: list[np.ndarray]):
        """Pack multiple 3D polylines into a single fast pv.PolyData mesh."""
        if not lines_list:
            return None
        pts_parts = []
        cell_parts = []
        offset = 0
        for arr in lines_list:
            n = len(arr)
            if n < 2:
                continue
            pts_parts.append(arr)
            cell = np.empty(n + 1, dtype=np.int64)
            cell[0] = n
            cell[1:] = np.arange(offset, offset + n, dtype=np.int64)
            cell_parts.append(cell)
            offset += n
        if not pts_parts:
            return None
        return pv.PolyData(np.vstack(pts_parts), lines=np.concatenate(cell_parts))

    def calculate_hydro_basis(self):
        """Compute river thalwegs and deepest main river trunk from DEM (with caching)."""
        if not os.path.exists(self.dem_path):
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.hydro_data = compute_river_network(self.dem_path)
        finally:
            QApplication.restoreOverrideCursor()

        for attr in ("actor_hydro_main", "actor_hydro_major", "actor_hydro_minor"):
            act = getattr(self, attr, None)
            if act is not None:
                self.plotter.remove_actor(act)
                setattr(self, attr, None)

        minor_pd = self._lines_to_polydata(self.hydro_data["minor_lines"])
        if minor_pd is not None:
            self.actor_hydro_minor = self.plotter.add_mesh(
                minor_pd,
                color="#29b6f6",
                line_width=1.4,
                opacity=0.85,
                lighting=False,
                name="hydro_minor",
            )

        major_pd = self._lines_to_polydata(self.hydro_data["major_lines"])
        if major_pd is not None:
            self.actor_hydro_major = self.plotter.add_mesh(
                major_pd,
                color="#1976d2",
                line_width=2.8,
                opacity=0.95,
                lighting=False,
                name="hydro_major",
            )

        main_pd = self._lines_to_polydata(self.hydro_data["main_lines"])
        if main_pd is not None:
            self.actor_hydro_main = self.plotter.add_mesh(
                main_pd,
                color="#0d47a1",
                line_width=5.2,
                opacity=1.0,
                lighting=False,
                name="hydro_main",
            )

        st = self.hydro_data["stats"]
        relief_span = round(st["max_z"] - st["deepest_z"])
        self.lbl_hydro_info.setText(
            f"Главный базис: {st['deepest_z']} м (врез до {relief_span} м, выход {st['deepest_lat']}°N, {st['deepest_lon']}°E) · "
            f"Притоков: {st['major_count']}, ручьёв: {st['minor_count']}"
        )
        self.toggle_hydro_sublayers()

    def on_toggle_hydro_rivers(self, state: bool):
        """Auto-compute river thalwegs on first check, then toggle visibility."""
        if state and self.hydro_data is None:
            self.calculate_hydro_basis()
        else:
            self.toggle_hydro_sublayers()

    def toggle_hydro_sublayers(self, _state=None):
        master_on = self.grp_hydro.isChecked()
        show_rivers = master_on and self.chk_hydro_rivers.isChecked()
        if show_rivers and self.hydro_data is None:
            self.calculate_hydro_basis()
            return
        show_springs = master_on and self.is_editor_mode and self.chk_hydro_springs.isChecked()
        show_ponors = master_on and self.chk_hydro_ponors.isChecked()

        if self.actor_hydro_main is not None:
            self.actor_hydro_main.SetVisibility(show_rivers)
        if self.actor_hydro_major is not None:
            self.actor_hydro_major.SetVisibility(show_rivers)
        if self.actor_hydro_minor is not None:
            self.actor_hydro_minor.SetVisibility(show_rivers)
        for cid, act in self.actor_ponors.items():
            cave = next((c for c in self.caves if c.get('id') == cid), None)
            allowed = self.is_editor_mode or not (cave and cave.get('admin_only', False))
            act.SetVisibility(show_ponors and allowed)
        for cid, act in self.actor_springs.items():
            cave = next((c for c in self.caves if c.get('id') == cid), None)
            allowed = self.is_editor_mode or not (cave and cave.get('admin_only', False))
            act.SetVisibility(show_springs and allowed)
        self.plotter.render()

    def filter_caves(self, text: str):
        query = text.strip().lower()
        for row_widget, name_lower in self.cave_rows.values():
            row_widget.setVisible(query in name_lower)

    def toggle_all_caves(self, state):
        for cid, cb in self.cave_checkboxes.items():
            cb.blockSignals(True)
            cb.setChecked(state)
            cb.blockSignals(False)
            self._set_cave_visibility(cid, state)
        self.plotter.render()

    def toggle_single_cave(self, cid, state):
        self._set_cave_visibility(cid, state)
        all_checked = all(cb.isChecked() for cb in self.cave_checkboxes.values())
        self.chk_all_caves.blockSignals(True)
        self.chk_all_caves.setChecked(all_checked)
        self.chk_all_caves.blockSignals(False)
        self.plotter.render()

    def _set_cave_visibility(self, cid, state):
        if cid in self.actor_markers:
            self.actor_markers[cid].SetVisibility(state)
        if cid in self.actor_caves:
            self.actor_caves[cid].SetVisibility(state)

    def eventFilter(self, obj, event):
        if obj is getattr(getattr(self, "plotter", None), "interactor", None):
            etype = event.type()
            if etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._lmb_down_pos = event.position()
            elif etype == QEvent.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
                self._lmb_down_pos = None
                self._handle_map_pick(event.position(), is_double_click=True)
            elif etype == QEvent.Type.MouseMove:
                if (
                    getattr(self, "btn_arrow_select", None)
                    and self.btn_arrow_select.isChecked()
                    and not self._adding_point_mode
                    and event.buttons() == Qt.MouseButton.NoButton
                ):
                    self._handle_hover_tooltip(event.position(), event.globalPosition().toPoint())
                else:
                    QToolTip.hideText()
            elif etype == QEvent.Type.Leave:
                QToolTip.hideText()
            elif etype == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                if self._lmb_down_pos is not None:
                    pos = event.position()
                    dx = pos.x() - self._lmb_down_pos.x()
                    dy = pos.y() - self._lmb_down_pos.y()
                    self._lmb_down_pos = None
                    if dx * dx + dy * dy <= 25.0:
                        self._handle_map_pick(pos, is_double_click=False)
        return super().eventFilter(obj, event)

    def _find_marker_at_display_pos(self, vx: float, vy: float, max_px: float = 14.0) -> str | None:
        """Return cave/ponor/spring ID under VTK display coords (vx, vy) via PropPicker or screen proximity."""
        self._prop_picker.Pick(vx, vy, 0, self.plotter.renderer)
        picked_actor = self._prop_picker.GetActor()
        if picked_actor is not None:
            for mapping in (self.actor_markers, self.actor_ponors, self.actor_springs):
                for cid, act in mapping.items():
                    if act is picked_actor:
                        return cid

        coord = vtk.vtkCoordinate()
        coord.SetCoordinateSystemToWorld()
        best_cid = None
        best_d2 = max_px * max_px
        for mapping in (self.actor_markers, self.actor_ponors, self.actor_springs):
            for cid, act in mapping.items():
                if not act.GetVisibility():
                    continue
                px, py, pz = act.GetPosition()
                coord.SetValue(px, py, pz)
                sx, sy = coord.GetComputedDisplayValue(self.plotter.renderer)
                d2 = (sx - vx) ** 2 + (sy - vy) ** 2
                if d2 <= best_d2:
                    best_d2 = d2
                    best_cid = cid
        return best_cid

    def _handle_hover_tooltip(self, qt_pos, global_pt):
        dpr = float(self.plotter.interactor.devicePixelRatioF())
        win_h = self.plotter.interactor.height()
        vx = float(qt_pos.x()) * dpr
        vy = float(win_h - qt_pos.y() - 1) * dpr
        cid = self._find_marker_at_display_pos(vx, vy, max_px=14.0 * dpr)
        if cid is not None:
            cave = next((c for c in self.caves if c.get("id") == cid), None)
            if cave is not None:
                QToolTip.showText(global_pt, cave.get("name", ""), self.plotter.interactor)
                return
        QToolTip.hideText()

    def _handle_map_pick(self, qt_pos, is_double_click: bool):
        dpr = float(self.plotter.interactor.devicePixelRatioF())
        win_h = self.plotter.interactor.height()
        vx = float(qt_pos.x()) * dpr
        vy = float(win_h - qt_pos.y() - 1) * dpr
        arrow_active = bool(getattr(self, "btn_arrow_select", None) and self.btn_arrow_select.isChecked())

        if not self._adding_point_mode:
            cid = self._find_marker_at_display_pos(vx, vy, max_px=14.0 * dpr)
            if cid is not None:
                if arrow_active and not is_double_click:
                    self.highlight_cave_in_3d(cid)
                    if self.table_window is not None and self.table_window.isVisible():
                        self.table_window.select_cave_by_id(cid)
                    return
                self.highlight_cave_in_3d(cid)
                self.open_cave_card(cid)
                return

        if arrow_active and not is_double_click and not self._adding_point_mode:
            return

        if self._world_picker.Pick(vx, vy, 0, self.plotter.renderer):
            pt = self._world_picker.GetPickPosition()
            self.on_pick_point(pt)

    def on_pick_point(self, point):
        """Handle either map-click new point placement (Editor mode) or marker inspection."""
        if point is None:
            return

        if self._adding_point_mode and hasattr(self, 'x0'):
            self.toggle_add_point_mode(False)
            lat_rad = np.radians(43.8)
            m_per_deg_lon = 111320.0 * np.cos(lat_rad)
            m_per_deg_lat = 110574.0
            lon = round(self.x0 + float(point[0]) / m_per_deg_lon, 6)
            lat = round(self.y0 + float(point[1]) / m_per_deg_lat, 6)
            dem_z = self.sample_dem_if_in_bounds(lon, lat)

            dlg = AddPointDialog(lat, lon, dem_z, parent=self)
            if dlg.exec() == QDialog.DialogCode.Accepted:
                vals = dlg.get_values()
                idx = len(self.caves) + 1
                ptype = vals["point_type"]
                default_names = {
                    "spring": f"Выход воды {idx}",
                    "ponor": f"Понор {idx}",
                    "cave": f"Пещера {idx}",
                    "arch": f"Арка {idx}",
                    "grotto": f"Грот {idx}",
                    "unknown": f"Объект {idx}",
                }
                name = vals["name"] or default_names.get(ptype, f"Объект {idx}")
                color = "#0091ea" if ptype in ("spring", "ponor") else pick_cave_color(len(self.caves))
                new_obj = {
                    "id": f"pt_{idx}_{abs(hash(name)) % 10000}",
                    "name": name,
                    "point_type": ptype,
                    "admin_only": vals["admin_only"],
                    "lat": lat,
                    "lon": lon,
                    "altitude": round(dem_z, 1) if dem_z is not None else round(float(point[2]), 1),
                    "length": vals["length"],
                    "depth": vals["depth"],
                    "has_survey": False,
                    "survey_file": "",
                    "survey_segments": [],
                    "photo": "",
                    "note": vals["note"],
                    "color": color,
                }
                self.caves.append(new_obj)
                self._persist_caves()
                if ptype == "spring" and self.is_editor_mode:
                    self.chk_hydro_springs.setChecked(True)
                elif ptype == "ponor":
                    self.chk_hydro_ponors.setChecked(True)
                self.rebuild_caves_layer()
                if self.table_window is not None:
                    self.table_window.set_caves(self.caves)
                    self.table_window.select_cave_by_id(new_obj["id"])
            return

        tol = max(25.0, min(180.0, self.get_visible_span_m() * 0.015))
        for cave in self.caves:
            if not self.is_editor_mode and cave.get('admin_only', False):
                continue
            if '_scene_pos' not in cave:
                continue
            cx, cy, cz = cave['_scene_pos']
            dist = np.sqrt((point[0] - cx) ** 2 + (point[1] - cy) ** 2 + (point[2] - cz) ** 2)
            if dist < tol:
                self.open_cave_card(cave['id'])
                return

        if self.grp_hydro.isChecked() and self.chk_hydro_rivers.isChecked() and self.hydro_data is not None:
            tol = max(45.0, min(250.0, self.get_visible_span_m() * 0.015))
            hit = find_nearest_river(self.hydro_data, float(point[0]), float(point[1]), max_dist_m=tol)
            if hit is not None:
                sid = hit["stream_id"]
                cur_name = self.river_names.get(sid, "")
                dlg = RiverInfoDialog(hit, cur_name, self.is_editor_mode, parent=self)
                if dlg.exec() == QDialog.DialogCode.Accepted and self.is_editor_mode:
                    new_name = dlg.get_name()
                    if new_name:
                        self.river_names[sid] = new_name
                    else:
                        self.river_names.pop(sid, None)
                    save_river_names(self.river_names_path, self.river_names)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    viewer = Caves3DApp()
    viewer.show()
    sys.exit(app.exec())
