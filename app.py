from __future__ import annotations
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import dsp_corrector
from dsp_corrector import CorrectionResult

AUDIO_EXTS = {".wav", ".aif", ".aiff", ".flac"}

PRESETS: dict[str, tuple[float, float] | None] = {
    "EBU R128 (-23 LUFS / -1.0 dBTP)": (-23.0, -1.0),
    "Streaming (-14 LUFS / -1.0 dBTP)": (-14.0, -1.0),
    "Apple/Podcast (-16 LUFS / -1.0 dBTP)": (-16.0, -1.0),
    "Netflix (-27 LUFS / -2.0 dBTP)": (-27.0, -2.0),
    "Custom": None,
}

DARK_QSS = """
QMainWindow, QWidget { background-color: #14171c; color: #e2e6ed; font-family: -apple-system, 'Segoe UI', sans-serif; font-size: 12px; }
QGroupBox { border: 1px solid #282e38; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: 600; color: #9aa4b4; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
QPushButton { background-color: #232934; border: 1px solid #343d4d; border-radius: 4px; padding: 5px 11px; color: #e6ebf2; font-weight: 500; }
QPushButton:hover { background-color: #2d3544; border-color: #4b5870; }
QPushButton:checked { background-color: #1d4d4f; border-color: #2db7b9; color: #7ff5f7; }
QPushButton#primaryBtn { background-color: #1b6ca8; border-color: #2989cf; color: #ffffff; font-weight: 600; }
QPushButton#primaryBtn:hover { background-color: #227ec2; }
QComboBox, QDoubleSpinBox, QLineEdit { background-color: #1b1f27; border: 1px solid #303744; border-radius: 4px; padding: 4px 7px; color: #e6ebf2; }
QTableWidget { background-color: #181c22; alternate-background-color: #1c2028; gridline-color: #262c36; border: 1px solid #282e38; border-radius: 5px; selection-background-color: #243b55; }
QHeaderView::section { background-color: #20252e; color: #9fb0c7; border: none; border-right: 1px solid #2b323e; border-bottom: 1px solid #2b323e; padding: 6px; font-weight: 600; }
"""


class WorkerSignals(QtCore.QObject):
    stage = QtCore.Signal(int, str)
    done = QtCore.Signal(int, object)
    error = QtCore.Signal(int, str)


class CorrectionWorker(QtCore.QRunnable):
    def __init__(
        self,
        row: int,
        in_path: Path,
        out_path: Path,
        target_lufs: float,
        target_tp: float,
        max_lra: float | None,
        max_st: float | None,
        dither: bool,
    ) -> None:
        super().__init__()
        self.row = row
        self.in_path = in_path
        self.out_path = out_path
        self.target_lufs = target_lufs
        self.target_tp = target_tp
        self.max_lra = max_lra
        self.max_st = max_st
        self.dither = dither
        self.signals = WorkerSignals()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            res = dsp_corrector.process_file(
                input_path=self.in_path,
                output_path=self.out_path,
                target_lufs=self.target_lufs,
                target_tp=self.target_tp,
                max_lra=self.max_lra,
                max_st=self.max_st,
                dither=self.dither,
                progress_cb=lambda st: self.signals.stage.emit(self.row, st),
            )
            self.signals.done.emit(self.row, res)
        except Exception as exc:
            self.signals.error.emit(self.row, str(exc))


class ShortTermGraph(QtWidgets.QWidget):
    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(190)
        self.title = "Select a processed file to view Short-Term Loudness (3s) timeline"
        self.t_in: np.ndarray | None = None
        self.v_in: np.ndarray | None = None
        self.t_out: np.ndarray | None = None
        self.v_out: np.ndarray | None = None
        self.target_lufs: float = -23.0

    def set_data(self, title: str, res: CorrectionResult | None, target_lufs: float) -> None:
        self.target_lufs = target_lufs
        if res is None:
            self.title = title
            self.t_in = self.v_in = self.t_out = self.v_out = None
        else:
            self.title = f"{title}  |  In: {res.anld.integrated:.2f} LUFS -> Out: {res.vrfy.integrated:.2f} LUFS ({res.mode})"
            self.t_in, self.v_in = res.anld.st_timeline_times, res.anld.st_timeline_vals
            self.t_out, self.v_out = res.vrfy.st_timeline_times, res.vrfy.st_timeline_vals
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        p.fillRect(rect, QtGui.QColor("#161a21"))
        p.setPen(QtGui.QColor("#282e38"))
        p.drawRoundedRect(rect.adjusted(0, 0, -1, -1), 5, 5)

        ml, mr, mt, mb = 50, 18, 28, 26
        plot = QtCore.QRectF(ml, mt, max(10, rect.width() - ml - mr), max(10, rect.height() - mt - mb))

        p.setPen(QtGui.QColor("#9fb0c7"))
        p.drawText(QtCore.QPointF(ml, 18), self.title)

        if self.v_in is None or self.v_out is None or self.v_in.size == 0:
            p.setPen(QtGui.QColor("#5b6577"))
            p.drawText(plot, QtCore.Qt.AlignmentFlag.AlignCenter, "No Short-Term timeline loaded")
            return

        valid_vals = np.concatenate([self.v_in[self.v_in > -75.0], self.v_out[self.v_out > -75.0], np.array([self.target_lufs])])
        y_min = float(np.floor(min(np.min(valid_vals) - 3.0, self.target_lufs - 8.0) / 5.0) * 5.0)
        y_max = float(np.ceil(max(np.max(valid_vals) + 3.0, self.target_lufs + 6.0, -3.0) / 5.0) * 5.0)
        y_min = max(y_min, -70.0)
        if y_max - y_min < 10.0:
            y_max = y_min + 10.0

        t_max = max(float(np.max(self.t_in)), float(np.max(self.t_out)), 0.1)

        def map_pt(t: float, val: float) -> QtCore.QPointF:
            x = plot.left() + (t / t_max) * plot.width()
            vc = min(max(val, y_min), y_max)
            y = plot.bottom() - ((vc - y_min) / (y_max - y_min)) * plot.height()
            return QtCore.QPointF(x, y)

        grid_pen = QtGui.QPen(QtGui.QColor("#232934"), 1, QtCore.Qt.PenStyle.SolidLine)
        step_db = 5.0 if (y_max - y_min) <= 35.0 else 10.0
        db = y_min
        while db <= y_max + 1e-6:
            pt = map_pt(0.0, db)
            p.setPen(grid_pen)
            p.drawLine(QtCore.QPointF(plot.left(), pt.y()), QtCore.QPointF(plot.right(), pt.y()))
            p.setPen(QtGui.QColor("#6d788c"))
            p.drawText(QtCore.QRectF(4, pt.y() - 8, ml - 8, 16), QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter, f"{db:.0f}")
            db += step_db

        for i in range(6):
            tx = t_max * i / 5.0
            px = plot.left() + (i / 5.0) * plot.width()
            p.setPen(grid_pen)
            p.drawLine(QtCore.QPointF(px, plot.top()), QtCore.QPointF(px, plot.bottom()))
            p.setPen(QtGui.QColor("#6d788c"))
            p.drawText(QtCore.QRectF(px - 22, plot.bottom() + 4, 44, 16), QtCore.Qt.AlignmentFlag.AlignCenter, f"{tx:.1f}s")

        tgt_y = map_pt(0.0, self.target_lufs).y()
        p.setPen(QtGui.QPen(QtGui.QColor("#f5a623"), 1.3, QtCore.Qt.PenStyle.DashLine))
        p.drawLine(QtCore.QPointF(plot.left(), tgt_y), QtCore.QPointF(plot.right(), tgt_y))

        def draw_curve(ts: np.ndarray, vs: np.ndarray, color: str, width: float) -> None:
            if ts.size == 0:
                return
            path = QtGui.QPainterPath()
            path.moveTo(map_pt(float(ts[0]), float(vs[0])))
            for idx in range(1, ts.size):
                path.lineTo(map_pt(float(ts[idx]), float(vs[idx])))
            p.setPen(QtGui.QPen(QtGui.QColor(color), width))
            p.drawPath(path)

        draw_curve(self.t_in, self.v_in, "#7a899f", 1.5)
        draw_curve(self.t_out, self.v_out, "#2ce0c8", 2.0)

        lx = plot.right() - 250
        p.setPen(QtGui.QPen(QtGui.QColor("#7a899f"), 2))
        p.drawLine(QtCore.QPointF(lx, 14), QtCore.QPointF(lx + 16, 14))
        p.setPen(QtGui.QColor("#9fb0c7"))
        p.drawText(QtCore.QPointF(lx + 21, 18), "Before")
        p.setPen(QtGui.QPen(QtGui.QColor("#2ce0c8"), 2))
        p.drawLine(QtCore.QPointF(lx + 75, 14), QtCore.QPointF(lx + 91, 14))
        p.drawText(QtCore.QPointF(lx + 96, 18), "After")
        p.setPen(QtGui.QPen(QtGui.QColor("#f5a623"), 1.5, QtCore.Qt.PenStyle.DashLine))
        p.drawLine(QtCore.QPointF(lx + 142, 14), QtCore.QPointF(lx + 158, 14))
        p.drawText(QtCore.QPointF(lx + 163, 18), f"Target ({self.target_lufs:.1f})")


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("LoudGuard — Offline Loudness & True Peak Batch Processor")
        self.resize(1120, 720)
        self.setAcceptDrops(True)

        self.pool = QtCore.QThreadPool(self)
        self.pool.setMaxThreadCount(max(1, (os.cpu_count() or 2) // 2))

        self.files: list[Path] = []
        self.results: dict[int, CorrectionResult] = {}
        self.row_targets: dict[int, float] = {}
        self.watched_dir: Path | None = None
        self.watcher = QtCore.QFileSystemWatcher(self)
        self.watcher.directoryChanged.connect(self._scan_watched_folder)
        self._syncing_preset = False

        self._build_ui()

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        top_bar = QtWidgets.QHBoxLayout()
        btn_add = QtWidgets.QPushButton("Add Files")
        btn_add.clicked.connect(self._add_files_dialog)
        self.btn_watch = QtWidgets.QPushButton("Watch Folder")
        self.btn_watch.setCheckable(True)
        self.btn_watch.clicked.connect(self._toggle_watch_folder)
        btn_run = QtWidgets.QPushButton("Process Batch")
        btn_run.setObjectName("primaryBtn")
        btn_run.clicked.connect(self.process_pending)
        btn_clear = QtWidgets.QPushButton("Clear")
        btn_clear.clicked.connect(self._clear_queue)
        btn_export = QtWidgets.QPushButton("Export CSV/JSON QC")
        btn_export.clicked.connect(self._export_qc_report)

        for w in (btn_add, self.btn_watch, btn_run, btn_clear, btn_export):
            top_bar.addWidget(w)
        top_bar.addStretch(1)
        self.lbl_pool = QtWidgets.QLabel(f"Workers: {self.pool.maxThreadCount()}")
        top_bar.addWidget(self.lbl_pool)
        root.addLayout(top_bar)

        cfg_box = QtWidgets.QGroupBox("Target Loudness, Dynamics Guard & Export")
        cfg_grid = QtWidgets.QGridLayout(cfg_box)

        cfg_grid.addWidget(QtWidgets.QLabel("Preset:"), 0, 0)
        self.cmb_preset = QtWidgets.QComboBox()
        self.cmb_preset.addItems(list(PRESETS.keys()))
        self.cmb_preset.currentTextChanged.connect(self._on_preset_changed)
        cfg_grid.addWidget(self.cmb_preset, 0, 1)

        cfg_grid.addWidget(QtWidgets.QLabel("Target LUFS:"), 0, 2)
        self.spn_lufs = QtWidgets.QDoubleSpinBox()
        self.spn_lufs.setRange(-60.0, -5.0)
        self.spn_lufs.setDecimals(1)
        self.spn_lufs.setSingleStep(0.5)
        self.spn_lufs.setValue(-23.0)
        self.spn_lufs.valueChanged.connect(self._mark_custom_preset)
        cfg_grid.addWidget(self.spn_lufs, 0, 3)

        cfg_grid.addWidget(QtWidgets.QLabel("Max True Peak (dBTP):"), 0, 4)
        self.spn_tp = QtWidgets.QDoubleSpinBox()
        self.spn_tp.setRange(-12.0, 0.0)
        self.spn_tp.setDecimals(1)
        self.spn_tp.setSingleStep(0.1)
        self.spn_tp.setValue(-1.0)
        self.spn_tp.valueChanged.connect(self._mark_custom_preset)
        cfg_grid.addWidget(self.spn_tp, 0, 5)

        self.chk_dither = QtWidgets.QCheckBox("TPDF Dither (PCM 16/24)")
        self.chk_dither.setChecked(True)
        cfg_grid.addWidget(self.chk_dither, 0, 6)

        self.chk_lra = QtWidgets.QCheckBox("Max LRA (LU):")
        self.spn_lra = QtWidgets.QDoubleSpinBox()
        self.spn_lra.setRange(2.0, 30.0)
        self.spn_lra.setDecimals(1)
        self.spn_lra.setValue(7.0)
        self.spn_lra.setEnabled(False)
        self.chk_lra.toggled.connect(self.spn_lra.setEnabled)
        cfg_grid.addWidget(self.chk_lra, 1, 0)
        cfg_grid.addWidget(self.spn_lra, 1, 1)

        self.chk_st = QtWidgets.QCheckBox("Max Short-Term (LUFS):")
        self.spn_st = QtWidgets.QDoubleSpinBox()
        self.spn_st.setRange(-55.0, -3.0)
        self.spn_st.setDecimals(1)
        self.spn_st.setValue(-18.0)
        self.spn_st.setEnabled(False)
        self.chk_st.toggled.connect(self.spn_st.setEnabled)
        cfg_grid.addWidget(self.chk_st, 1, 2)
        cfg_grid.addWidget(self.spn_st, 1, 3)

        cfg_grid.addWidget(QtWidgets.QLabel("Output Folder:"), 1, 4)
        out_row = QtWidgets.QHBoxLayout()
        self.edt_outdir = QtWidgets.QLineEdit()
        self.edt_outdir.setPlaceholderText("Same as source folder")
        btn_browse = QtWidgets.QPushButton("...")
        btn_browse.setFixedWidth(30)
        btn_browse.clicked.connect(self._browse_outdir)
        out_row.addWidget(self.edt_outdir)
        out_row.addWidget(btn_browse)
        cfg_grid.addLayout(out_row, 1, 5)

        suf_row = QtWidgets.QHBoxLayout()
        suf_row.addWidget(QtWidgets.QLabel("Suffix:"))
        self.edt_suffix = QtWidgets.QLineEdit("_norm")
        self.edt_suffix.setFixedWidth(75)
        suf_row.addWidget(self.edt_suffix)
        cfg_grid.addLayout(suf_row, 1, 6)

        root.addWidget(cfg_box)

        cols = ["File", "Status", "In LUFS", "Out LUFS", "Out TP", "LRA", "Max GR", "Mode"]
        self.table = QtWidgets.QTableWidget(0, len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for c in range(1, len(cols)):
            hdr.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        root.addWidget(self.table, stretch=3)

        self.graph = ShortTermGraph(self)
        root.addWidget(self.graph, stretch=2)

    def _on_preset_changed(self, name: str) -> None:
        vals = PRESETS.get(name)
        if vals is None:
            return
        self._syncing_preset = True
        self.spn_lufs.setValue(vals[0])
        self.spn_tp.setValue(vals[1])
        self._syncing_preset = False

    def _mark_custom_preset(self) -> None:
        if not self._syncing_preset:
            self.cmb_preset.setCurrentText("Custom")

    def _browse_outdir(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self.edt_outdir.setText(folder)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        self.enqueue_paths(paths)

    def _add_files_dialog(self) -> None:
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Add Audio Files", "", "Audio Files (*.wav *.aif *.aiff *.flac)"
        )
        if files:
            self.enqueue_paths([Path(f) for f in files])

    def _toggle_watch_folder(self, checked: bool) -> None:
        if self.watched_dir is not None:
            self.watcher.removePath(str(self.watched_dir))
            self.watched_dir = None
        if not checked:
            self.btn_watch.setText("Watch Folder")
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder to Watch")
        if not folder:
            self.btn_watch.setChecked(False)
            return
        self.watched_dir = Path(folder)
        self.watcher.addPath(str(self.watched_dir))
        self.btn_watch.setText(f"Watching: {self.watched_dir.name}")
        self._scan_watched_folder()

    def _scan_watched_folder(self) -> None:
        if self.watched_dir is None or not self.watched_dir.exists():
            return
        suffix = self.edt_suffix.text().strip() or "_norm"
        candidates = [
            p for p in sorted(self.watched_dir.iterdir())
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not p.stem.endswith(suffix)
        ]
        added = self.enqueue_paths(candidates)
        if added > 0:
            self.process_pending()

    def enqueue_paths(self, paths: list[Path]) -> int:
        existing = {p.resolve() for p in self.files}
        suffix = self.edt_suffix.text().strip() or "_norm"
        found: list[Path] = []
        for p in paths:
            if p.is_dir():
                for sub in sorted(p.rglob("*")):
                    if sub.is_file() and sub.suffix.lower() in AUDIO_EXTS and not sub.stem.endswith(suffix):
                        found.append(sub)
            elif p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                found.append(p)

        added = 0
        for f in found:
            rp = f.resolve()
            if rp in existing:
                continue
            existing.add(rp)
            row = self.table.rowCount()
            self.files.append(f)
            self.table.insertRow(row)
            self._set_cell(row, 0, f.name, align_left=True)
            self._set_status(row, "QUEUED")
            for c in range(2, 8):
                self._set_cell(row, c, "—")
            added += 1
        return added

    def _set_cell(self, row: int, col: int, text: str, align_left: bool = False, color: str | None = None) -> None:
        item = self.table.item(row, col)
        if item is None:
            item = QtWidgets.QTableWidgetItem()
            self.table.setItem(row, col, item)
        item.setText(text)
        align = QtCore.Qt.AlignmentFlag.AlignVCenter | (
            QtCore.Qt.AlignmentFlag.AlignLeft if align_left else QtCore.Qt.AlignmentFlag.AlignRight
        )
        item.setTextAlignment(align)
        if color:
            item.setForeground(QtGui.QColor(color))

    def _set_status(self, row: int, status: str) -> None:
        palette = {
            "QUEUED": "#8b96a8",
            "ANLD": "#54a8ff",
            "COLD": "#f5a623",
            "VRFY": "#c586ff",
            "PASS": "#2ee59d",
            "FAIL": "#ff5f6d",
        }
        self._set_cell(row, 1, status, color=palette.get(status, "#e2e6ed"))

    def _build_output_path(self, in_path: Path) -> Path:
        out_dir_txt = self.edt_outdir.text().strip()
        out_dir = Path(out_dir_txt) if out_dir_txt else in_path.parent
        suffix = self.edt_suffix.text().strip() or "_norm"
        candidate = out_dir / f"{in_path.stem}{suffix}{in_path.suffix}"
        if candidate.resolve() == in_path.resolve():
            candidate = out_dir / f"{in_path.stem}_norm{in_path.suffix}"
        return candidate

    def process_pending(self) -> None:
        target_lufs = float(self.spn_lufs.value())
        target_tp = float(self.spn_tp.value())
        max_lra = float(self.spn_lra.value()) if self.chk_lra.isChecked() else None
        max_st = float(self.spn_st.value()) if self.chk_st.isChecked() else None
        dither = self.chk_dither.isChecked()

        for row, in_path in enumerate(self.files):
            st_item = self.table.item(row, 1)
            if st_item and st_item.text() in {"ANLD", "COLD", "VRFY", "PASS"}:
                continue
            out_path = self._build_output_path(in_path)
            self.row_targets[row] = target_lufs
            worker = CorrectionWorker(row, in_path, out_path, target_lufs, target_tp, max_lra, max_st, dither)
            worker.signals.stage.connect(self._set_status)
            worker.signals.done.connect(self._on_worker_done)
            worker.signals.error.connect(self._on_worker_error)
            self.pool.start(worker)

    def _on_worker_done(self, row: int, res: CorrectionResult) -> None:
        self.results[row] = res
        self._set_status(row, "PASS" if res.passed else "FAIL")
        self._set_cell(row, 2, f"{res.anld.integrated:.2f} LUFS")
        self._set_cell(row, 3, f"{res.vrfy.integrated:.2f} LUFS")
        self._set_cell(row, 4, f"{res.vrfy.true_peak:.2f} dBTP")
        self._set_cell(row, 5, f"{res.vrfy.lra:.2f} LU")
        self._set_cell(row, 6, f"-{res.max_gr_db:.2f} dB" if res.max_gr_db > 0.005 else "0.00 dB")
        self._set_cell(row, 7, res.mode)
        if self.table.currentRow() == row or self.table.currentRow() < 0:
            self.table.selectRow(row)
            self._on_selection_changed()

    def _on_worker_error(self, row: int, msg: str) -> None:
        self._set_status(row, "FAIL")
        self._set_cell(row, 7, f"ERR: {msg[:32]}")

    def _on_selection_changed(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.files):
            self.graph.set_data("Select a processed file to view Short-Term Loudness (3s) timeline", None, self.spn_lufs.value())
            return
        res = self.results.get(row)
        tgt = self.row_targets.get(row, float(self.spn_lufs.value()))
        self.graph.set_data(self.files[row].name, res, tgt)

    def _clear_queue(self) -> None:
        self.pool.waitForDone(200)
        self.table.setRowCount(0)
        self.files.clear()
        self.results.clear()
        self.row_targets.clear()
        self.graph.set_data("Select a processed file to view Short-Term Loudness (3s) timeline", None, self.spn_lufs.value())

    def _export_qc_report(self) -> None:
        if not self.results:
            QtWidgets.QMessageBox.information(self, "Export QC", "No processed results available to export.")
            return
        path_str, flt = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export QC Report", "loudguard_qc.csv", "CSV Report (*.csv);;JSON Report (*.json)"
        )
        if not path_str:
            return
        out_p = Path(path_str)
        rows_data = []
        for idx in sorted(self.results.keys()):
            r = self.results[idx]
            rows_data.append({
                "file": Path(r.input_path).name,
                "input_path": r.input_path,
                "output_path": r.output_path,
                "status": "PASS" if r.passed else "FAIL",
                "in_lufs": round(r.anld.integrated, 3),
                "in_tp_dbtp": round(r.anld.true_peak, 3),
                "in_lra_lu": round(r.anld.lra, 3),
                "out_lufs": round(r.vrfy.integrated, 3),
                "out_tp_dbtp": round(r.vrfy.true_peak, 3),
                "out_lra_lu": round(r.vrfy.lra, 3),
                "out_st_max_lufs": round(r.vrfy.short_term_max, 3),
                "max_gr_db": round(r.max_gr_db, 3),
                "mode": r.mode,
            })
        if out_p.suffix.lower() == ".json" or "JSON" in flt:
            out_p.write_text(json.dumps(rows_data, indent=2), encoding="utf-8")
        else:
            with out_p.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows_data[0].keys()))
                writer.writeheader()
                writer.writerows(rows_data)


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
