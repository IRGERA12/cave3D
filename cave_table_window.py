"""
Separate non-modal Caves & Water Outlets Table window for viewing (all users)
and editing (admin mode).
- In Viewer mode (default): hides Lat/Lon coordinates and admin-only points
  (such as working water outlets / springs).
- In Editor mode: shows all columns & points, supports .gdb / .kml / .kmz / Excel
  import, clipboard paste, map-click point placement, and JSON save.
"""

import os
import shutil
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLineEdit,
    QLabel, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QMessageBox, QFileDialog, QWidget,
    QApplication, QComboBox, QInputDialog, QTabWidget,
    QRadioButton, QDialogButtonBox
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QShortcut

from cave_io import (
    POINT_TYPE_LABELS,
    parse_point_type,
    parse_garmin_gdb,
    parse_kml_or_kmz,
    parse_survey_only_file,
    parse_excel_file,
    parse_clipboard_tsv,
    merge_caves,
    parse_coord,
    parse_float,
    pick_cave_color,
    resolve_marker_color,
    is_spring_point,
    is_ponor_point,
    is_hydro_point,
    compute_cave_status,
    export_catalog_excel,
)


COLUMNS = [
    "№",
    "Название",
    "Тип",
    "Широта (Lat)",
    "Долгота (Lon)",
    "Высота (м)",
    "ЦМР (м)",
    "Длина (м)",
    "Амплитуда (м)",
    "Топосъемка",
    "План / разрез",
    "Фото",
    "Статус",
    "Только админ",
    "Описание",
    "Примечание",
]

COL = {name: i for i, name in enumerate(COLUMNS)}
HIDDEN_IN_VIEWER = (COL["Широта (Lat)"], COL["Долгота (Lon)"], COL["Только админ"], COL["Статус"])


class AltitudeConflictDialog(QDialog):
    """Prompt editor to choose between .lox elevation, DEM elevation, or custom value."""
    def __init__(self, cave_name: str, lox_alt: float, dem_alt: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Выбор высоты: {cave_name}")
        self.setFixedWidth(400)
        self.setStyleSheet("""
            QDialog { background-color: #ffffff; color: #1f2328; font-family: 'Segoe UI', sans-serif; font-size: 13px; }
            QLineEdit { background-color: #ffffff; color: #1f2328; border: 1px solid #d0d7de; border-radius: 5px; padding: 4px 8px; }
            QPushButton { background-color: #f6f8fa; color: #1f2328; border: 1px solid #d0d7de; border-radius: 5px; padding: 6px 12px; }
        """)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        msg = QLabel(
            f"Для «<b>{cave_name}</b>» отметка высоты из .lox отличается от рельефа ЦМР (DEM).\n"
            "Выберите, какую высоту записать в каталог:"
        )
        msg.setWordWrap(True)
        layout.addWidget(msg)

        self.rb_lox = QRadioButton(f"Из топосъёмки (.lox): {lox_alt:.1f} м")
        self.rb_dem = QRadioButton(f"По рельефу ЦМР (DEM): {dem_alt:.1f} м")
        self.rb_custom = QRadioButton("Ввести своё значение (м):")
        self.rb_dem.setChecked(True)

        self.edit_custom = QLineEdit(f"{dem_alt:.1f}")
        self.edit_custom.setEnabled(False)
        self.rb_custom.toggled.connect(self.edit_custom.setEnabled)

        layout.addWidget(self.rb_lox)
        layout.addWidget(self.rb_dem)
        custom_row = QHBoxLayout()
        custom_row.addWidget(self.rb_custom)
        custom_row.addWidget(self.edit_custom, 1)
        layout.addLayout(custom_row)

        self._lox_alt = round(float(lox_alt), 1)
        self._dem_alt = round(float(dem_alt), 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_altitude(self) -> float:
        if self.rb_lox.isChecked():
            return self._lox_alt
        if self.rb_custom.isChecked():
            val = parse_float(self.edit_custom.text())
            if val is not None:
                return round(val, 1)
        return self._dem_alt


class CaveTableWindow(QDialog):
    """Non-modal table window with separate tabs for Caves and Ponors/Water Outlets."""
    caves_saved = pyqtSignal(list)
    caves_deleted = pyqtSignal(list)
    sinkholes_added = pyqtSignal(list)
    cave_selected = pyqtSignal(str)
    focus_cave_requested = pyqtSignal(str)
    editor_mode_changed = pyqtSignal(bool)
    add_point_on_map_requested = pyqtSignal()
    sync_excel_requested = pyqtSignal()

    def __init__(self, caves: list[dict], dem_sampler=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Каталог объектов (пещеры, поноры и выходы ручьёв)")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMinMaxButtonsHint)
        self.resize(1220, 660)

        self._caves = [dict(c) for c in caves]
        self._deleted_names = set()
        self._dem_sampler = dem_sampler
        self._editor_mode = False
        self._dirty = False
        self._populating = False

        self._init_ui()
        self.set_caves(self._caves)

    def _init_ui(self):
        self.setStyleSheet("""
            QDialog {
                background-color: #ffffff;
                color: #1f2328;
                font-family: 'Segoe UI', sans-serif;
                font-size: 13px;
            }
            QLineEdit, QComboBox {
                background-color: #ffffff;
                color: #1f2328;
                border: 1px solid #d0d7de;
                border-radius: 5px;
                padding: 4px 8px;
            }
            QLineEdit:focus { border: 1px solid #0969da; }
            QPushButton {
                background-color: #f6f8fa;
                color: #1f2328;
                border: 1px solid #d0d7de;
                border-radius: 5px;
                padding: 6px 10px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #eaeef2; }
            QPushButton#PrimaryBtn {
                background-color: #0969da;
                color: #ffffff;
                border: 1px solid #0969da;
                font-weight: 600;
            }
            QPushButton#PrimaryBtn:hover { background-color: #0860ca; }
            QPushButton#EditorUnlockBtn {
                background-color: #ffffff;
                color: #1f2328;
                border: 1px solid #d0d7de;
            }
            QPushButton#EditorActiveBtn {
                background-color: #fff8c5;
                color: #7d4e00;
                border: 1px solid #d4a72c;
                font-weight: 600;
            }
            QPushButton#DangerBtn {
                background-color: #ffffff;
                color: #cf222e;
                border: 1px solid #d0d7de;
            }
            QPushButton#DangerBtn:hover { background-color: #ffebe9; }
            QTableWidget {
                background-color: #ffffff;
                alternate-background-color: #f8f9fa;
                color: #1f2328;
                gridline-color: #e1e4e8;
                border: 1px solid #d0d7de;
                selection-background-color: #ddf4ff;
                selection-color: #1f2328;
            }
            QHeaderView::section {
                background-color: #f6f8fa;
                color: #1f2328;
                padding: 6px 8px;
                border: none;
                border-right: 1px solid #d0d7de;
                border-bottom: 1px solid #d0d7de;
                font-weight: 600;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        # Top row
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Поиск по названию...")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setMaximumWidth(240)
        self.search_edit.textChanged.connect(self._apply_filter)
        top_bar.addWidget(self.search_edit)

        self.status_filter = QComboBox()
        self.status_filter.addItems(["Все статусы", "Только недоделанные", "Только готовые"])
        self.status_filter.currentIndexChanged.connect(lambda: self._apply_filter(self.search_edit.text()))
        self.status_filter.setVisible(False)
        top_bar.addWidget(self.status_filter)

        self.lbl_count = QLabel("Объектов: 0")
        self.lbl_count.setStyleSheet("color: #57606a;")
        top_bar.addWidget(self.lbl_count)

        top_bar.addStretch()

        self.btn_export_excel = QPushButton("Выгрузить в Excel")
        self.btn_export_excel.setToolTip("Сохранить полный каталог и статусы готовности в data/caves_catalog.xlsx")
        self.btn_export_excel.clicked.connect(self._export_excel)
        self.btn_export_excel.setVisible(False)
        top_bar.addWidget(self.btn_export_excel)

        self.btn_sync_excel = QPushButton("🔄 Загрузить из Excel")
        self.btn_sync_excel.setToolTip("Перечитать правки из data/caves_catalog.xlsx в программу")
        self.btn_sync_excel.clicked.connect(self.sync_excel_requested.emit)
        top_bar.addWidget(self.btn_sync_excel)

        self.btn_focus_3d = QPushButton("Показать в 3D")
        self.btn_focus_3d.setToolTip("Приблизить выбранный объект на 3D-сцене")
        self.btn_focus_3d.clicked.connect(self._focus_selected_cave)
        top_bar.addWidget(self.btn_focus_3d)

        self.btn_toggle_editor = QPushButton("🔓 Включить редактор")
        self.btn_toggle_editor.setObjectName("EditorUnlockBtn")
        self.btn_toggle_editor.clicked.connect(self._on_toggle_editor_clicked)
        top_bar.addWidget(self.btn_toggle_editor)

        layout.addLayout(top_bar)

        # Editor toolbar
        self.editor_bar = QWidget()
        eb_layout = QHBoxLayout(self.editor_bar)
        eb_layout.setContentsMargins(0, 0, 0, 0)
        eb_layout.setSpacing(6)

        btn_import = QPushButton("Импорт (GDB / KML / Excel)")
        btn_import.clicked.connect(self._import_from_file)
        eb_layout.addWidget(btn_import)

        btn_paste = QPushButton("Вставить из Excel")
        btn_paste.setToolTip("Вставить скопированные в Excel строки (Ctrl+V)")
        btn_paste.clicked.connect(self._paste_from_clipboard)
        eb_layout.addWidget(btn_paste)

        btn_map_pick = QPushButton("+ Поставить на карте")
        btn_map_pick.setToolTip("Кликнуть на рельефе в 3D/2D для создания новой точки")
        btn_map_pick.clicked.connect(self.add_point_on_map_requested.emit)
        eb_layout.addWidget(btn_map_pick)

        btn_add = QPushButton("+ Строка")
        btn_add.clicked.connect(self._add_empty_row)
        eb_layout.addWidget(btn_add)

        btn_del = QPushButton("− Удалить")
        btn_del.setObjectName("DangerBtn")
        btn_del.clicked.connect(self._delete_selected_rows)
        eb_layout.addWidget(btn_del)

        btn_survey = QPushButton("Топосъёмка (LOX / KML)")
        btn_survey.setToolTip("Привязать 3D-топосъёмку Therion (.lox) или KML/KMZ к выделенной пещере")
        btn_survey.clicked.connect(self._attach_survey_to_selected)
        eb_layout.addWidget(btn_survey)

        btn_plan = QPushButton("План / разрез")
        btn_plan.setToolTip("Загрузить файл плана/разреза топосъёмки (.pdf, .png, .jpg, .bmp)")
        btn_plan.clicked.connect(self._attach_plan_to_selected)
        eb_layout.addWidget(btn_plan)

        btn_photo = QPushButton("Фото")
        btn_photo.clicked.connect(self._attach_photo_to_selected)
        eb_layout.addWidget(btn_photo)

        eb_layout.addStretch()

        self.btn_save = QPushButton("Сохранить и обновить 3D")
        self.btn_save.setObjectName("PrimaryBtn")
        self.btn_save.clicked.connect(self._save_changes)
        eb_layout.addWidget(self.btn_save)

        self.editor_bar.setVisible(False)
        layout.addWidget(self.editor_bar)

        # Tabbed tables: 0 = Caves (and unknown), 1 = Ponors & Water Outlets
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane { border: none; }
            QTabBar::tab {
                background: #f6f8fa;
                color: #57606a;
                border: 1px solid #d0d7de;
                border-bottom: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                padding: 6px 14px;
                margin-right: 4px;
                font-weight: 500;
            }
            QTabBar::tab:selected {
                background: #ffffff;
                color: #1f2328;
                font-weight: 600;
            }
        """)
        self.table_caves = self._create_table_widget()
        self.table_hydro = self._create_table_widget()
        self.tabs.addTab(self.table_caves, "Пещеры, арки, гроты (0)")
        self.tabs.addTab(self.table_hydro, "Поноры и выходы ручьёв (0)")
        self.tabs.currentChanged.connect(self._on_tab_changed)

        layout.addWidget(self.tabs, 1)

        self.lbl_status = QLabel(
            "Режим просмотра: координаты и служебные/гидрогеологические точки скрыты. "
            "Двойной клик по строке приближает объект в 3D."
        )
        self.lbl_status.setStyleSheet("color: #57606a; font-size: 12px;")
        layout.addWidget(self.lbl_status)

        self._apply_column_visibility()

    def _create_table_widget(self) -> QTableWidget:
        tbl = QTableWidget(0, len(COLUMNS))
        tbl.setHorizontalHeaderLabels(COLUMNS)
        tbl.setAlternatingRowColors(True)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.verticalHeader().setVisible(False)
        tbl.setSortingEnabled(False)

        header = tbl.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        tbl.setColumnWidth(COL["№"], 40)
        tbl.setColumnWidth(COL["Название"], 200)
        tbl.setColumnWidth(COL["Тип"], 120)
        tbl.setColumnWidth(COL["Широта (Lat)"], 95)
        tbl.setColumnWidth(COL["Долгота (Lon)"], 95)
        tbl.setColumnWidth(COL["Высота (м)"], 82)
        tbl.setColumnWidth(COL["ЦМР (м)"], 78)
        tbl.setColumnWidth(COL["Длина (м)"], 82)
        tbl.setColumnWidth(COL["Амплитуда (м)"], 95)
        tbl.setColumnWidth(COL["Топосъемка"], 130)
        tbl.setColumnWidth(COL["План / разрез"], 130)
        tbl.setColumnWidth(COL["Фото"], 120)
        tbl.setColumnWidth(COL["Статус"], 95)
        tbl.setColumnWidth(COL["Только админ"], 95)
        tbl.setColumnWidth(COL["Описание"], 240)

        tbl.itemChanged.connect(lambda item, t=tbl: self._on_item_changed(t, item))
        tbl.itemDoubleClicked.connect(lambda item, t=tbl: self._on_row_double_clicked(t, item))
        tbl.itemSelectionChanged.connect(lambda t=tbl: self._on_selection_changed(t))
        QShortcut(QKeySequence.StandardKey.Copy, tbl).activated.connect(self._copy_selection)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), tbl).activated.connect(lambda t=tbl: self._clear_selected_cell(t))
        return tbl

    def _clear_selected_cell(self, tbl: QTableWidget):
        if not self._editor_mode or tbl is not self._active_table():
            return
        row = tbl.currentRow()
        col = tbl.currentColumn()
        if row < 0 or col not in (COL["Фото"], COL["План / разрез"]):
            return
        it = tbl.item(row, col)
        if it is not None:
            it.setText("")

    def _on_tab_changed(self, _idx: int):
        self._update_count_label()
        self._on_selection_changed(self._active_table())

    def _on_selection_changed(self, tbl: QTableWidget):
        if self._populating or tbl is not self._active_table():
            return
        cid = self._row_cave_id(tbl, tbl.currentRow())
        if cid:
            self.cave_selected.emit(cid)

    def _active_table(self) -> QTableWidget:
        return self.table_hydro if self.tabs.currentIndex() == 1 else self.table_caves

    def _find_cave_by_id(self, cid: str):
        for idx, c in enumerate(self._caves):
            if c.get("id") == cid:
                return idx, c
        return -1, None

    @staticmethod
    def _row_cave_id(tbl: QTableWidget, row: int) -> str | None:
        if row < 0 or row >= tbl.rowCount():
            return None
        it = tbl.item(row, COL["№"])
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def _apply_column_visibility(self):
        for tbl in (self.table_caves, self.table_hydro):
            for c_idx in HIDDEN_IN_VIEWER:
                tbl.setColumnHidden(c_idx, not self._editor_mode)

    def set_caves(self, caves: list[dict]):
        self._caves = [dict(c) for c in caves]
        self._deleted_names.clear()
        self._dirty = False
        self._populate_table()

    def is_editor_mode(self) -> bool:
        return self._editor_mode

    def set_editor_mode_external(self, enabled: bool):
        if enabled != self._editor_mode:
            self._set_editor_mode(enabled)

    def select_cave_by_id(self, cave_id: str):
        for tab_idx, tbl in enumerate((self.table_caves, self.table_hydro)):
            for row in range(tbl.rowCount()):
                item = tbl.item(row, COL["№"])
                if item and item.data(Qt.ItemDataRole.UserRole) == cave_id and not tbl.isRowHidden(row):
                    self.tabs.setCurrentIndex(tab_idx)
                    tbl.selectRow(row)
                    tbl.scrollToItem(item)
                    return

    def _populate_table(self):
        self._populating = True
        cave_items = []
        hydro_items = []
        for idx, cave in enumerate(self._caves):
            if not cave.get("id"):
                cave["id"] = f"cave_{idx + 1}"
            ptype = cave.get("point_type")
            if ptype not in POINT_TYPE_LABELS:
                ptype = "spring" if is_spring_point(cave) else ("ponor" if is_ponor_point(cave) else "cave")
                cave["point_type"] = ptype
            if "admin_only" not in cave:
                cave["admin_only"] = (ptype == "spring")
            if is_hydro_point(cave):
                hydro_items.append(cave)
            else:
                cave_items.append(cave)

        self._fill_table_widget(self.table_caves, cave_items)
        self._fill_table_widget(self.table_hydro, hydro_items)
        self.tabs.setTabText(0, f"Пещеры, арки, гроты ({len(cave_items)})")
        self.tabs.setTabText(1, f"Поноры и выходы ручьёв ({len(hydro_items)})")

        self._populating = False
        self._apply_column_visibility()
        self._apply_filter(self.search_edit.text())

    def _fill_table_widget(self, tbl: QTableWidget, items: list[dict]):
        tbl.setRowCount(0)
        tbl.setRowCount(len(items))
        type_options = ["Пещера", "Понор", "Выход воды", "Арка", "Грот", "Воронка", "Неизвестно"]
        type_colors = {
            "cave": "#1f2328",
            "ponor": "#0277bd",
            "spring": "#0277bd",
            "arch": "#7c3aed",
            "grotto": "#0f766e",
            "sinkhole": "#795548",
            "unknown": "#6e7781",
        }

        for row, cave in enumerate(items):
            cid = cave["id"]
            ptype = cave.get("point_type", "cave")

            # Col №
            it_num = QTableWidgetItem(str(row + 1))
            it_num.setData(Qt.ItemDataRole.UserRole, cid)
            it_num.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            it_num.setFlags(it_num.flags() & ~Qt.ItemFlag.ItemIsEditable)
            dot_color = QColor(resolve_marker_color(cave, row))
            it_num.setForeground(dot_color)
            tbl.setItem(row, COL["№"], it_num)

            # Col Название
            tbl.setItem(row, COL["Название"], QTableWidgetItem(cave.get("name", "")))

            # Col Тип
            type_label = POINT_TYPE_LABELS.get(ptype, "Пещера")
            if self._editor_mode:
                it_type_bg = QTableWidgetItem("")
                it_type_bg.setFlags(it_type_bg.flags() & ~Qt.ItemFlag.ItemIsEditable)
                tbl.setItem(row, COL["Тип"], it_type_bg)
                combo = QComboBox()
                combo.addItems(type_options)
                combo.setCurrentText(type_label)
                combo.currentTextChanged.connect(lambda txt, c_id=cid: self._on_type_changed(c_id, txt))
                tbl.setCellWidget(row, COL["Тип"], combo)
            else:
                it_type = QTableWidgetItem(type_label)
                it_type.setFlags(it_type.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it_type.setForeground(QColor(type_colors.get(ptype, "#1f2328")))
                tbl.setItem(row, COL["Тип"], it_type)

            # Col Lat / Lon
            lat = cave.get("lat")
            lon = cave.get("lon")
            if lat is None and "coords" in cave:
                lon, lat = cave["coords"][0], cave["coords"][1]
            tbl.setItem(row, COL["Широта (Lat)"], self._num_item(lat, fmt="{:.6f}"))
            tbl.setItem(row, COL["Долгота (Lon)"], self._num_item(lon, fmt="{:.6f}"))

            # Col Высота (каталог)
            tbl.setItem(row, COL["Высота (м)"], self._num_item(cave.get("altitude"), fmt="{:.0f}"))

            # Col ЦМР (DEM)
            dem_z = cave.get("dem_altitude")
            if dem_z is None and self._dem_sampler and lat is not None and lon is not None:
                dem_z = self._dem_sampler(lon, lat)
            it_dem = self._num_item(dem_z, fmt="{:.0f}")
            it_dem.setFlags(it_dem.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it_dem.setForeground(QColor("#57606a"))
            tbl.setItem(row, COL["ЦМР (м)"], it_dem)

            # Col Длина / Амплитуда
            tbl.setItem(row, COL["Длина (м)"], self._num_item(cave.get("length"), fmt="{:.0f}"))
            tbl.setItem(row, COL["Амплитуда (м)"], self._num_item(cave.get("depth"), fmt="{:.0f}"))

            # Col Топосъемка
            has_survey = bool(cave.get("has_survey", False))
            surv_file = os.path.basename(cave.get("survey_file", "")) if cave.get("survey_file") else ""
            surv_text = f"Есть ({surv_file})" if (has_survey and surv_file) else ("Есть" if has_survey else "Нет")
            it_surv = QTableWidgetItem(surv_text)
            it_surv.setCheckState(Qt.CheckState.Checked if has_survey else Qt.CheckState.Unchecked)
            it_surv.setFlags(
                (it_surv.flags() | Qt.ItemFlag.ItemIsUserCheckable) & ~Qt.ItemFlag.ItemIsEditable
                if self._editor_mode
                else (it_surv.flags() & ~Qt.ItemFlag.ItemIsUserCheckable & ~Qt.ItemFlag.ItemIsEditable)
            )
            it_surv.setForeground(QColor("#1a7f37" if has_survey else "#bc4c00"))
            tbl.setItem(row, COL["Топосъемка"], it_surv)

            # Col План / разрез
            plan_path = cave.get("survey_image", "")
            plan_name = os.path.basename(plan_path) if plan_path else "—"
            it_plan = QTableWidgetItem(plan_name)
            it_plan.setData(Qt.ItemDataRole.UserRole, plan_path)
            if not self._editor_mode:
                it_plan.setFlags(it_plan.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it_plan.setForeground(QColor("#1a7f37" if plan_path else "#57606a"))
            tbl.setItem(row, COL["План / разрез"], it_plan)

            # Col Фото
            photo_path = cave.get("photo", "")
            photo_name = os.path.basename(photo_path) if photo_path else "—"
            it_photo = QTableWidgetItem(photo_name)
            it_photo.setData(Qt.ItemDataRole.UserRole, photo_path)
            if not self._editor_mode:
                it_photo.setFlags(it_photo.flags() & ~Qt.ItemFlag.ItemIsEditable)
            tbl.setItem(row, COL["Фото"], it_photo)

            # Col Статус
            status_lbl, missing_lbl = compute_cave_status(cave)
            it_status = QTableWidgetItem(status_lbl)
            it_status.setFlags(it_status.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it_status.setToolTip(f"Не хватает: {missing_lbl}" if missing_lbl != "—" else "Все основные данные заполнены")
            st_colors = {"Готово": "#1a7f37", "Частично": "#9a6700", "Нет данных": "#cf222e"}
            it_status.setForeground(QColor(st_colors.get(status_lbl, "#57606a")))
            tbl.setItem(row, COL["Статус"], it_status)

            # Col Только админ
            adm_only = bool(cave.get("admin_only", False))
            it_adm = QTableWidgetItem("Скрыто" if adm_only else "Видно всем")
            it_adm.setCheckState(Qt.CheckState.Checked if adm_only else Qt.CheckState.Unchecked)
            it_adm.setFlags(
                (it_adm.flags() | Qt.ItemFlag.ItemIsUserCheckable) & ~Qt.ItemFlag.ItemIsEditable
                if self._editor_mode
                else (it_adm.flags() & ~Qt.ItemFlag.ItemIsUserCheckable & ~Qt.ItemFlag.ItemIsEditable)
            )
            it_adm.setForeground(QColor("#7d4e00" if adm_only else "#57606a"))
            tbl.setItem(row, COL["Только админ"], it_adm)

            # Col Описание
            desc_text = (cave.get("description") or "").strip()
            it_desc = QTableWidgetItem(desc_text)
            it_desc.setToolTip(desc_text)
            tbl.setItem(row, COL["Описание"], it_desc)

            # Col Примечание
            tbl.setItem(row, COL["Примечание"], QTableWidgetItem(cave.get("note", "")))

    @staticmethod
    def _num_item(val, fmt: str) -> QTableWidgetItem:
        text = fmt.format(val) if val is not None else "—"
        it = QTableWidgetItem(text)
        it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return it

    def _apply_filter(self, text: str):
        q = text.strip().lower()
        st_idx = self.status_filter.currentIndex() if self._editor_mode else 0
        self._tab_counts = {}
        for tab_idx, tbl in enumerate((self.table_caves, self.table_hydro)):
            visible_count = 0
            total_allowed = 0
            for row in range(tbl.rowCount()):
                cid = self._row_cave_id(tbl, row)
                _, cave = self._find_cave_by_id(cid)
                if cave is None:
                    tbl.setRowHidden(row, True)
                    continue
                if not self._editor_mode and cave.get("admin_only", False):
                    tbl.setRowHidden(row, True)
                    continue
                total_allowed += 1
                name_item = tbl.item(row, COL["Название"])
                name = name_item.text().lower() if name_item else ""
                show = (q in name)
                if show and st_idx > 0:
                    status_lbl, _ = compute_cave_status(cave)
                    if st_idx == 1 and status_lbl == "Готово":
                        show = False
                    elif st_idx == 2 and status_lbl != "Готово":
                        show = False
                tbl.setRowHidden(row, not show)
                if show:
                    visible_count += 1
            self._tab_counts[tab_idx] = (visible_count, total_allowed)
        self.tabs.setTabText(0, f"Пещеры, арки, гроты ({self._tab_counts[0][1]})")
        self.tabs.setTabText(1, f"Поноры и выходы ручьёв ({self._tab_counts[1][1]})")
        self._update_count_label()

    def _update_count_label(self):
        tab_idx = self.tabs.currentIndex() if hasattr(self, "tabs") else 0
        vis, tot = getattr(self, "_tab_counts", {}).get(tab_idx, (0, 0))
        q = self.search_edit.text().strip()
        st_idx = self.status_filter.currentIndex() if self._editor_mode else 0
        self.lbl_count.setText(f"Объектов: {vis} / {tot}" if (q or st_idx > 0) else f"Объектов: {tot}")

    def _on_type_changed(self, cid: str, type_text: str):
        if self._populating or not self._editor_mode:
            return
        _, cave = self._find_cave_by_id(cid)
        if cave is None:
            return
        new_ptype = parse_point_type(type_text)
        old_hydro = is_hydro_point(cave)
        cave["point_type"] = new_ptype
        cave["admin_only"] = (new_ptype == "spring")
        self._dirty = True
        new_hydro = is_hydro_point(cave)

        self._populate_table()
        if new_ptype == "sinkhole":
            self.lbl_status.setText(
                f"«{cave.get('name', '')}» → Воронка (при нажатии «Сохранить и обновить 3D» перенесётся в слой воронок и уйдёт из таблицы)."
            )
        elif old_hydro != new_hydro:
            dest_name = "Поноры и выходы ручьёв" if new_hydro else "Пещеры, арки, гроты"
            self.lbl_status.setText(
                f"«{cave.get('name', '')}» → {POINT_TYPE_LABELS.get(new_ptype, '')} "
                f"(перенесено во вкладку «{dest_name}»). Нажмите «Сохранить и обновить 3D»."
            )

    def _confirm_discard_or_save_before_view(self) -> bool:
        """If dirty, ask user whether to save before returning to Viewer mode. Returns False if cancelled."""
        if not self._dirty:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Несохранённые изменения")
        box.setText("В таблице есть несохранённые изменения. Сохранить их перед переходом в режим просмотра?")
        btn_save = box.addButton("Сохранить", QMessageBox.ButtonRole.AcceptRole)
        btn_discard = box.addButton("Не сохранять", QMessageBox.ButtonRole.DestructiveRole)
        btn_cancel = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_save)
        box.exec()
        clicked = box.clickedButton()
        if clicked == btn_cancel or clicked is None:
            return False
        if clicked == btn_save:
            self._save_changes()
        else:
            self._dirty = False
        return True

    def _on_toggle_editor_clicked(self):
        if not self._editor_mode:
            ans = QMessageBox.question(
                self,
                "Режим редактора",
                "Включить режим редактирования базы?\n\n"
                "В этом режиме открываются координаты, выходы подземных вод (источники), "
                "импорт файлов и добавление точек кликом по карте.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
            self._set_editor_mode(True)
        else:
            if not self._confirm_discard_or_save_before_view():
                return
            self._set_editor_mode(False)

    def closeEvent(self, event):
        if self._editor_mode:
            if not self._confirm_discard_or_save_before_view():
                event.ignore()
                return
            self._set_editor_mode(False)
        super().closeEvent(event)

    def _set_editor_mode(self, enabled: bool):
        self._editor_mode = enabled
        self.editor_bar.setVisible(enabled)
        self.status_filter.setVisible(enabled)
        self.btn_export_excel.setVisible(enabled)
        triggers = (
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        ) if enabled else QAbstractItemView.EditTrigger.NoEditTriggers
        for tbl in (self.table_caves, self.table_hydro):
            tbl.setEditTriggers(triggers)

        if enabled:
            self.btn_toggle_editor.setText("🔒 Вернуться в просмотр")
            self.btn_toggle_editor.setObjectName("EditorActiveBtn")
            self.lbl_status.setText(
                "Режим редактора: доступны координаты, источники, смена типа (Пещера/Понор/Выход воды) и импорт."
            )
        else:
            self.btn_toggle_editor.setText("🔓 Включить редактор")
            self.btn_toggle_editor.setObjectName("EditorUnlockBtn")
            self.lbl_status.setText(
                "Режим просмотра: координаты и служебные/гидрогеологические точки скрыты. "
                "Двойной клик по строке приближает объект в 3D."
            )
        self.btn_toggle_editor.style().unpolish(self.btn_toggle_editor)
        self.btn_toggle_editor.style().polish(self.btn_toggle_editor)
        self._populate_table()
        self.editor_mode_changed.emit(enabled)

    def _on_item_changed(self, tbl: QTableWidget, item: QTableWidgetItem):
        if self._populating or not self._editor_mode:
            return
        row = item.row()
        col = item.column()
        cid = self._row_cave_id(tbl, row)
        _, cave = self._find_cave_by_id(cid)
        if cave is None:
            return
        self._dirty = True

        if col == COL["Название"]:
            cave["name"] = item.text().strip()
        elif col == COL["Широта (Lat)"]:
            val = parse_coord(item.text())
            cave["lat"] = round(val, 6) if val is not None else None
            self._refresh_dem_cell(tbl, row, cave)
        elif col == COL["Долгота (Lon)"]:
            val = parse_coord(item.text())
            cave["lon"] = round(val, 6) if val is not None else None
            self._refresh_dem_cell(tbl, row, cave)
        elif col == COL["Высота (м)"]:
            val = parse_float(item.text())
            cave["altitude"] = round(val, 1) if val is not None else None
        elif col == COL["Длина (м)"]:
            val = parse_float(item.text())
            cave["length"] = round(val, 1) if val is not None else None
        elif col == COL["Амплитуда (м)"]:
            val = parse_float(item.text())
            cave["depth"] = round(val, 1) if val is not None else None
        elif col == COL["Топосъемка"]:
            checked = item.checkState() == Qt.CheckState.Checked
            cave["has_survey"] = checked
            surv_file = os.path.basename(cave.get("survey_file", "")) if cave.get("survey_file") else ""
            self._populating = True
            item.setText(f"Есть ({surv_file})" if (checked and surv_file) else ("Есть" if checked else "Нет"))
            item.setForeground(QColor("#1a7f37" if checked else "#bc4c00"))
            self._populating = False
        elif col == COL["Только админ"]:
            checked = item.checkState() == Qt.CheckState.Checked
            cave["admin_only"] = checked
            self._populating = True
            item.setText("Скрыто" if checked else "Видно всем")
            item.setForeground(QColor("#7d4e00" if checked else "#57606a"))
            self._populating = False
        elif col == COL["План / разрез"]:
            txt = item.text().strip()
            if not txt or txt in ("—", "-", "нет", "Нет"):
                cave["survey_image"] = ""
                self._populating = True
                item.setText("—")
                item.setData(Qt.ItemDataRole.UserRole, "")
                item.setForeground(QColor("#57606a"))
                self._populating = False
            else:
                cave["survey_image"] = txt if ("/" in txt or "\\" in txt) else os.path.join("data", "plans", txt)
        elif col == COL["Фото"]:
            txt = item.text().strip()
            if not txt or txt in ("—", "-", "нет", "Нет"):
                cave["photo"] = ""
                self._populating = True
                item.setText("—")
                item.setData(Qt.ItemDataRole.UserRole, "")
                self._populating = False
            else:
                cave["photo"] = txt if ("/" in txt or "\\" in txt) else os.path.join("data", "photos", txt)
        elif col == COL["Описание"]:
            cave["description"] = item.text().strip()
        elif col == COL["Примечание"]:
            cave["note"] = item.text().strip()
            it_num = tbl.item(row, COL["№"])
            if it_num:
                self._populating = True
                it_num.setForeground(QColor(resolve_marker_color(cave, row)))
                self._populating = False

        if col in (
            COL["Широта (Lat)"], COL["Долгота (Lon)"], COL["Длина (м)"],
            COL["Амплитуда (м)"], COL["Фото"], COL["Описание"], COL["Примечание"]
        ):
            self._refresh_status_cell(tbl, row, cave)

    def _refresh_status_cell(self, tbl: QTableWidget, row: int, cave: dict):
        status_lbl, missing_lbl = compute_cave_status(cave)
        self._populating = True
        it_st = tbl.item(row, COL["Статус"])
        if it_st:
            it_st.setText(status_lbl)
            it_st.setToolTip(f"Не хватает: {missing_lbl}" if missing_lbl != "—" else "Все основные данные заполнены")
            st_colors = {"Готово": "#1a7f37", "Частично": "#9a6700", "Нет данных": "#cf222e"}
            it_st.setForeground(QColor(st_colors.get(status_lbl, "#57606a")))
        self._populating = False

    def _refresh_dem_cell(self, tbl: QTableWidget, row: int, cave: dict):
        if not self._dem_sampler:
            return
        lat, lon = cave.get("lat"), cave.get("lon")
        dem_z = self._dem_sampler(lon, lat) if (lat is not None and lon is not None) else None
        cave["dem_altitude"] = dem_z
        self._populating = True
        it_dem = tbl.item(row, COL["ЦМР (м)"])
        if it_dem:
            it_dem.setText(f"{dem_z:.0f}" if dem_z is not None else "—")
        self._populating = False

    def _on_row_double_clicked(self, tbl: QTableWidget, item: QTableWidgetItem):
        if not self._editor_mode:
            self._focus_selected_cave()
            return
        if item.column() == COL["Описание"]:
            row = item.row()
            cid = self._row_cave_id(tbl, row)
            _, cave = self._find_cave_by_id(cid)
            if cave is not None:
                cur_text = cave.get("description", "")
                new_text, ok = QInputDialog.getMultiLineText(
                    self,
                    f"Описание: {cave.get('name', '')}",
                    "Краткое описание (будет отображаться при клике в 3D):",
                    cur_text,
                )
                if ok:
                    cave["description"] = new_text.strip()
                    self._dirty = True
                    self._populating = True
                    item.setText(new_text.strip())
                    item.setToolTip(new_text.strip())
                    self._populating = False
                    self._refresh_status_cell(tbl, row, cave)

    def _focus_selected_cave(self):
        tbl = self._active_table()
        cid = self._row_cave_id(tbl, tbl.currentRow())
        if cid:
            self.focus_cave_requested.emit(cid)

    def _import_from_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Импорт точек (пещеры и источники)",
            "",
            "Все поддерживаемые (*.gdb *.kml *.kmz *.xlsx *.xlsm *.xls *.csv);;"
            "Garmin MapSource (*.gdb);;"
            "Google Earth / Therion (*.kml *.kmz);;"
            "Excel / CSV (*.xlsx *.xlsm *.xls *.csv)",
        )
        if not path:
            return

        ext = os.path.splitext(path)[1].lower()
        try:
            if ext == ".gdb":
                imported = parse_garmin_gdb(path)
            elif ext in (".kml", ".kmz"):
                imported = parse_kml_or_kmz(path)
            elif ext in (".xlsx", ".xlsm", ".xls", ".csv"):
                imported = parse_excel_file(path)
            else:
                QMessageBox.warning(self, "Формат не поддерживается", f"Неизвестное расширение: {ext}")
                return
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка импорта", f"Не удалось прочитать файл:\n{exc}")
            return

        if not imported:
            QMessageBox.information(self, "Импорт", "В выбранном файле не найдено записей.")
            return

        self._apply_imported_caves(imported, source_label=os.path.basename(path))

    def _paste_from_clipboard(self):
        text = QApplication.clipboard().text()
        if not text.strip():
            QMessageBox.information(self, "Буфер обмена пуст", "Сначала скопируйте строки таблицы в Excel (Ctrl+C).")
            return
        imported = parse_clipboard_tsv(text)
        if not imported:
            QMessageBox.warning(self, "Вставка из Excel", "Не удалось распознать строки таблицы в буфере обмена.")
            return
        self._apply_imported_caves(imported, source_label="буфера Excel")

    def _apply_imported_caves(self, imported: list[dict], source_label: str):
        if not self._caves:
            self._caves = imported
            self._dirty = True
            self._populate_table()
            self.lbl_status.setText(f"Загружено {len(imported)} объектов из {source_label}. Нажмите «Сохранить и обновить 3D».")
            return

        box = QMessageBox(self)
        box.setWindowTitle("Импорт данных")
        box.setText(f"Найдено {len(imported)} записей из «{source_label}».\nКак применить к текущему списку?")
        btn_merge = box.addButton("Объединить (по имени)", QMessageBox.ButtonRole.AcceptRole)
        btn_replace = box.addButton("Заменить всё", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.exec()

        clicked = box.clickedButton()
        if clicked == btn_merge:
            merged, upd, add = merge_caves(self._caves, imported)
            self._caves = merged
            self._dirty = True
            self._populate_table()
            self.lbl_status.setText(
                f"Импорт из {source_label}: обновлено {upd}, добавлено {add}. Нажмите «Сохранить и обновить 3D»."
            )
        elif clicked == btn_replace:
            self._caves = imported
            self._dirty = True
            self._populate_table()
            self.lbl_status.setText(
                f"Список заменён ({len(imported)} объектов из {source_label}). Нажмите «Сохранить и обновить 3D»."
            )

    def _add_empty_row(self):
        idx = len(self._caves) + 1
        in_hydro_tab = (self.tabs.currentIndex() == 1)
        ptype = "ponor" if in_hydro_tab else "cave"
        new_cave = {
            "id": f"manual_{idx}_{len(self._caves)}",
            "name": f"{'Понор' if in_hydro_tab else 'Новый объект'} {idx}",
            "point_type": ptype,
            "admin_only": False,
            "lat": None,
            "lon": None,
            "altitude": None,
            "length": None,
            "depth": None,
            "has_survey": False,
            "survey_file": "",
            "survey_segments": [],
            "photo": "",
            "note": "",
            "color": pick_cave_color(len(self._caves)),
        }
        self._caves.append(new_cave)
        self._dirty = True
        self._populate_table()
        self.select_cave_by_id(new_cave["id"])

    def _delete_selected_rows(self):
        tbl = self._active_table()
        rows = sorted({idx.row() for idx in tbl.selectedIndexes()}, reverse=True)
        cids = {self._row_cave_id(tbl, r) for r in rows} - {None}
        if not cids:
            QMessageBox.information(self, "Удаление", "Выберите одну или несколько строк в таблице.")
            return
        ans = QMessageBox.question(
            self,
            "Удаление строк",
            f"Удалить выбранные объекты ({len(cids)} шт.) из таблицы?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        for c in self._caves:
            if c.get("id") in cids and c.get("name"):
                self._deleted_names.add(c["name"].strip())
        self._caves = [c for c in self._caves if c.get("id") not in cids]
        self._dirty = True
        self._populate_table()

    def _attach_survey_to_selected(self):
        tbl = self._active_table()
        cid = self._row_cave_id(tbl, tbl.currentRow())
        _, cave = self._find_cave_by_id(cid)
        if cave is None:
            QMessageBox.information(self, "Топосъёмка", "Выберите строку объекта в таблице.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выбрать 3D-топосъёмку пещеры",
            "",
            "Все съёмки (*.lox *.kml *.kmz);;Therion 3D (*.lox);;Google Earth / KML (*.kml *.kmz)",
        )
        if not path:
            return
        parsed = parse_survey_only_file(path)
        if not parsed:
            QMessageBox.warning(self, "Топосъёмка", "Не удалось извлечь 3D-ходы или стены из выбранного файла.")
            return

        cave["has_survey"] = True
        survey_ref = parsed["survey_file"]
        if path.lower().endswith(".lox"):
            surveys_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "surveys")
            os.makedirs(surveys_dir, exist_ok=True)
            orig_name = os.path.basename(path)
            safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in (cid or "cave"))
            in_surveys_dir = (
                os.path.normcase(os.path.abspath(os.path.dirname(path)))
                == os.path.normcase(os.path.abspath(surveys_dir))
            )
            used_by_other = any(
                c.get("id") != cid
                and os.path.normcase(os.path.basename(c.get("survey_file") or "")) == os.path.normcase(orig_name)
                for c in self.caves
            )
            if in_surveys_dir and not used_by_other:
                dst_name = orig_name
            else:
                dst_name = orig_name if orig_name.startswith(f"{safe_id}_") else f"{safe_id}_{orig_name}"
                dst_path = os.path.join(surveys_dir, dst_name)
                if os.path.abspath(path) != os.path.abspath(dst_path):
                    shutil.copy2(path, dst_path)
            survey_ref = os.path.join("data", "surveys", dst_name)

        cave["survey_file"] = survey_ref
        cave["survey_segments"] = parsed.get("survey_segments", [])
        if cave.get("length") is None and parsed.get("length") is not None:
            cave["length"] = parsed["length"]
        if cave.get("depth") is None and parsed.get("depth") is not None:
            cave["depth"] = parsed["depth"]
        if (cave.get("lat") is None or cave.get("lon") is None):
            if parsed.get("lon") is not None and parsed.get("lat") is not None:
                cave["lon"] = parsed["lon"]
                cave["lat"] = parsed["lat"]
            elif parsed.get("survey_segments"):
                lon0, lat0, _ = parsed["survey_segments"][0][0]
                cave["lon"] = round(lon0, 6)
                cave["lat"] = round(lat0, 6)

        lox_alt = parsed.get("altitude")
        dem_alt = None
        if self._dem_sampler and cave.get("lat") is not None and cave.get("lon") is not None:
            dem_alt = self._dem_sampler(cave["lon"], cave["lat"])
            cave["dem_altitude"] = dem_alt

        if cave.get("altitude") is None:
            if lox_alt is not None and dem_alt is not None and abs(float(lox_alt) - float(dem_alt)) >= 1.0:
                dlg_alt = AltitudeConflictDialog(cave.get("name", ""), float(lox_alt), float(dem_alt), parent=self)
                if dlg_alt.exec() == QDialog.DialogCode.Accepted:
                    cave["altitude"] = dlg_alt.selected_altitude()
            elif lox_alt is not None:
                cave["altitude"] = lox_alt
            elif dem_alt is not None:
                cave["altitude"] = dem_alt

        self._dirty = True
        self._populate_table()
        self.select_cave_by_id(cid)

    def _attach_asset_to_selected(self, title: str, file_filter: str, subfolder: str, field: str):
        tbl = self._active_table()
        cid = self._row_cave_id(tbl, tbl.currentRow())
        idx, cave = self._find_cave_by_id(cid)
        if cave is None:
            QMessageBox.information(self, title, "Выберите строку объекта в таблице.")
            return
        path, _ = QFileDialog.getOpenFileName(self, title, "", file_filter)
        if not path:
            return
        target_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", subfolder)
        os.makedirs(target_dir, exist_ok=True)
        ext = os.path.splitext(path)[1].lower() or ".jpg"
        safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in (cid or f"cave_{idx + 1}"))
        dst_path = os.path.join(target_dir, f"{safe_id}{ext}")
        if os.path.abspath(path) != os.path.abspath(dst_path):
            shutil.copy2(path, dst_path)
        cave[field] = os.path.join("data", subfolder, f"{safe_id}{ext}")
        self._dirty = True
        self._populate_table()
        self.select_cave_by_id(cid)

    def _attach_photo_to_selected(self):
        self._attach_asset_to_selected(
            "Выбрать одно фото входа",
            "Изображения (*.jpg *.jpeg *.png *.bmp *.webp)",
            "photos",
            "photo",
        )

    def _attach_plan_to_selected(self):
        self._attach_asset_to_selected(
            "Выбрать план / разрез топосъёмки",
            "Планы и схемы (*.pdf *.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)",
            "plans",
            "survey_image",
        )

    def _export_excel(self):
        default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "caves_catalog.xlsx")
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить каталог в Excel", default_path, "Excel (*.xlsx)"
        )
        if not path:
            return
        try:
            export_catalog_excel(path, self._caves, base_dir=os.path.dirname(os.path.abspath(__file__)))
            self.lbl_status.setText(f"Каталог выгружен в Excel: {os.path.basename(path)}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", f"Не удалось сохранить Excel:\n{exc}")

    def _copy_selection(self):
        tbl = self._active_table()
        ranges = tbl.selectedRanges()
        if not ranges:
            return
        r = ranges[0]
        lines = []
        for row in range(r.topRow(), r.bottomRow() + 1):
            if tbl.isRowHidden(row):
                continue
            vals = []
            for col in range(r.leftColumn(), r.rightColumn() + 1):
                if tbl.isColumnHidden(col):
                    continue
                it = tbl.item(row, col)
                vals.append(it.text() if it else "")
            lines.append("\t".join(vals))
        if lines:
            QApplication.clipboard().setText("\n".join(lines))

    def _save_changes(self):
        # Commit any active inline cell editor before collecting data
        self.table_caves.clearFocus()
        self.table_hydro.clearFocus()
        self.setFocus()

        seen = set()
        for idx, c in enumerate(self._caves):
            cid = c.get("id") or f"cave_{idx + 1}"
            while cid in seen:
                cid = f"{cid}_{idx + 1}"
            c["id"] = cid
            seen.add(cid)
            if not c.get("color"):
                c["color"] = pick_cave_color(idx)

        sinkholes = [dict(c) for c in self._caves if c.get("point_type") == "sinkhole"]
        if sinkholes:
            self._caves = [c for c in self._caves if c.get("point_type") != "sinkhole"]

        self._dirty = False
        deleted_list = sorted(self._deleted_names)
        self._deleted_names.clear()
        if deleted_list:
            self.caves_deleted.emit(deleted_list)
        if sinkholes:
            self.sinkholes_added.emit(sinkholes)
        self.caves_saved.emit([dict(c) for c in self._caves])
        self.lbl_status.setText(f"Сохранено объектов: {len(self._caves)}. 3D-сцена обновлена.")
