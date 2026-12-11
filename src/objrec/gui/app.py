from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Qt, Signal, Slot
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QImage,
    QKeySequence,
    QPalette,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from objrec.common.types import Method, Problem, RecognitionResult
from objrec.gui.widgets import ImageView, StageStrip
from objrec.gui.worker import RecognitionWorker

IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
RESULT_KEY = "__result__"
PROBLEM_LABELS: dict[str, str] = {"rps": "rock-paper-scissors", "cards": "playing cards"}

STAGE_TITLES: dict[str, str] = {
    "skin_mask": "Skin mask",
    "face_removed_mask": "Face removed",
    "candidate_windows": "Candidate windows",
    "hand_roi": "Hand ROI",
    "white_smooth_mask": "White + smooth mask",
    "card_mask": "Card mask",
    "card_contour": "Card contour",
    "warped_card": "Warped card",
    "corner": "Rank/suit corner",
    "hog_vis": "HOG",
}

RPS_NAMES: dict[str, str] = {"rock": "Rock", "paper": "Paper", "scissors": "Scissors"}
RANK_NAMES: dict[str, str] = {"A": "Ace", "J": "Jack", "Q": "Queen", "K": "King"}
SUIT_NAMES: dict[str, str] = {"H": "Hearts", "D": "Diamonds", "C": "Clubs", "S": "Spades"}

ACCENT = "#3b82f6"

STYLESHEET = """
QWidget { font-size: 10pt; color: #e7e9ec; }
QMainWindow { background: #121417; }
QStatusBar { background: #121417; border-top: 1px solid #2a2e35; color: #9097a1; }
#sidebar { background: #181b1f; border-right: 1px solid #2a2e35; }
#sidebar QGroupBox { font-weight: 600; border: none; margin-top: 16px; padding-top: 6px; }
#sidebar QGroupBox::title { subcontrol-origin: margin; left: 0px; color: #9097a1; }
#appTitle { font-size: 12pt; font-weight: 600; color: #ffffff; }
#appSubtitle, #muted { color: #9097a1; }
#paneTitle { color: #c4c8ce; font-weight: 600; }
QTabWidget::pane { border: none; border-top: 1px solid #2a2e35; top: -1px; }
QTabBar { qproperty-drawBase: 0; }
QTabBar::tab {
    background: transparent; color: #9097a1; font-weight: 600;
    padding: 8px 20px; border: none; border-bottom: 2px solid transparent;
}
QTabBar::tab:selected { color: #ffffff; border-bottom: 2px solid #3b82f6; }
QTabBar::tab:hover:!selected { color: #e7e9ec; }
#imageView { background: #0c0d10; border: 1px solid #2a2e35; color: #6b727c; }
#stageStrip { border: 1px solid #2a2e35; background: #15181b; }
#stageButton { border: 1px solid transparent; border-radius: 4px; padding: 3px; color: #c4c8ce; font-size: 9pt; }
#stageButton:hover { background: #22262c; }
#stageButton:checked { border: 1px solid #3b82f6; background: #1c2635; }
QPushButton { padding: 6px 12px; border: 1px solid #343a42; border-radius: 4px; background: #22262c; color: #e7e9ec; }
QPushButton:hover { background: #2a2f36; }
QPushButton:disabled { color: #5c636d; background: #1d2025; border-color: #2a2e35; }
QPushButton#primary { background: #3b82f6; border-color: #3b82f6; color: #ffffff; font-weight: 600; }
QPushButton#primary:hover { background: #5193f7; }
QPushButton#primary:disabled { background: #243042; border-color: #243042; color: #6b7686; }
#resultLabel { font-size: 22pt; font-weight: 600; color: #ffffff; }
#resultDetail { color: #c4c8ce; }
#resultLabel[state="fail"] { color: #f87171; }
#metricValue { font-family: Consolas, "Cascadia Mono", monospace; color: #e7e9ec; }
#divider { color: #2a2e35; }
QRadioButton { spacing: 8px; }
QRadioButton::indicator { width: 12px; height: 12px; border-radius: 8px; border: 2px solid #5c636d; background: #121417; }
QRadioButton::indicator:hover { border-color: #9097a1; }
QRadioButton::indicator:checked { width: 8px; height: 8px; border: 4px solid #3b82f6; background: #ffffff; }
QRadioButton:disabled { color: #5c636d; }
"""


def build_palette() -> QPalette:
    palette = QPalette()
    colors = {
        QPalette.ColorRole.Window: "#121417",
        QPalette.ColorRole.WindowText: "#e7e9ec",
        QPalette.ColorRole.Base: "#1b1f24",
        QPalette.ColorRole.AlternateBase: "#181b1f",
        QPalette.ColorRole.Text: "#e7e9ec",
        QPalette.ColorRole.Button: "#22262c",
        QPalette.ColorRole.ButtonText: "#e7e9ec",
        QPalette.ColorRole.BrightText: "#ffffff",
        QPalette.ColorRole.Highlight: ACCENT,
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.Accent: ACCENT,
        QPalette.ColorRole.Link: ACCENT,
        QPalette.ColorRole.ToolTipBase: "#22262c",
        QPalette.ColorRole.ToolTipText: "#e7e9ec",
        QPalette.ColorRole.PlaceholderText: "#6b727c",
        QPalette.ColorRole.Light: "#3a4048",
        QPalette.ColorRole.Midlight: "#2a2f36",
        QPalette.ColorRole.Mid: "#22262c",
        QPalette.ColorRole.Dark: "#121417",
        QPalette.ColorRole.Shadow: "#000000",
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#5c636d"))
    return palette


def describe_label(problem: Problem, label: str) -> str:
    if problem == "rps":
        return RPS_NAMES.get(label, label)
    rank, suit = label[:-1], label[-1:]
    return f"{RANK_NAMES.get(rank, rank)} of {SUIT_NAMES.get(suit, suit)}"


def read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def draw_boxes(image_bgr: np.ndarray, result: RecognitionResult) -> np.ndarray:
    annotated = image_bgr.copy()
    scale = max(annotated.shape[:2]) / 700.0
    thickness = max(2, int(round(2 * scale)))
    font_scale = 0.6 * scale
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 160, 40), thickness)
        text = f"{box.label} {box.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        top = max(y1 - th - 8, 0)
        cv2.rectangle(annotated, (x1, top), (x1 + tw + 8, top + th + 8), (40, 160, 40), -1)
        cv2.putText(
            annotated, text, (x1 + 4, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA
        )
    return annotated


class MainWindow(QMainWindow):
    request_recognition = Signal(str, str, object)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Object Recognition - IF4073 Assignment 4")
        self.resize(1320, 820)
        self.setAcceptDrops(True)

        self._image: np.ndarray | None = None
        self._image_path: Path | None = None
        self._stages: dict[str, np.ndarray] = {}
        self._busy = False
        self._camera = None
        self._last_frame: QImage | None = None

        self._worker_thread = QThread(self)
        self._worker = RecognitionWorker()
        self._worker.moveToThread(self._worker_thread)
        self.request_recognition.connect(self._worker.run)
        self._worker.finished.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.status.connect(self._show_status)
        self._worker_thread.start()

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self._build_image_tab(), "Image")
        self.tabs.addTab(self._build_camera_tab(), "Camera (real-time)")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(12, 8, 12, 8)
        content_layout.addWidget(self.tabs)
        root.addWidget(content, 1)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())

        open_action = QAction(self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._open_image)
        run_action = QAction(self)
        run_action.setShortcuts([QKeySequence("Ctrl+R"), QKeySequence("F5")])
        run_action.triggered.connect(self._run)
        self.addActions([open_action, run_action])

        self._update_controls()

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(270)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(4)

        title = QLabel("Object Recognition")
        title.setObjectName("appTitle")
        subtitle = QLabel("Classical methods and YOLO")
        subtitle.setObjectName("appSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(6)

        self.problem_box = QGroupBox("Problem")
        problem_layout = QVBoxLayout(self.problem_box)
        problem_layout.setContentsMargins(0, 4, 0, 0)
        self.problem_group = QButtonGroup(self)
        self.rb_rps = QRadioButton("Rock-paper-scissors")
        self.rb_cards = QRadioButton("Playing cards")
        self.rb_rps.setChecked(True)
        for rb, key in ((self.rb_rps, "rps"), (self.rb_cards, "cards")):
            rb.setProperty("key", key)
            self.problem_group.addButton(rb)
            problem_layout.addWidget(rb)
        self.problem_group.buttonToggled.connect(self._on_problem_changed)
        layout.addWidget(self.problem_box)

        self.method_box = QGroupBox("Method")
        method_layout = QVBoxLayout(self.method_box)
        method_layout.setContentsMargins(0, 4, 0, 0)
        self.method_group = QButtonGroup(self)
        self.rb_classic = QRadioButton("Classical")
        self.rb_yolo = QRadioButton("YOLO")
        self.rb_classic.setChecked(True)
        for rb, key in ((self.rb_classic, "classic"), (self.rb_yolo, "yolo")):
            rb.setProperty("key", key)
            self.method_group.addButton(rb)
            method_layout.addWidget(rb)
        self.method_group.buttonToggled.connect(lambda *_: self._update_controls())

        self.image_box = QGroupBox("Input image")
        image_layout = QVBoxLayout(self.image_box)
        image_layout.setContentsMargins(0, 4, 0, 0)
        self.btn_open = QPushButton("Select Image")
        self.btn_open.clicked.connect(self._open_image)
        self.lbl_file = QLabel("No image loaded")
        self.lbl_file.setObjectName("muted")
        self.lbl_file.setWordWrap(True)
        image_layout.addWidget(self.btn_open)
        image_layout.addWidget(self.lbl_file)

        self.btn_run = QPushButton("Run Recognition")
        self.btn_run.setObjectName("primary")
        self.btn_run.clicked.connect(self._run)

        self.result_box = QGroupBox("Result")
        result_layout = QVBoxLayout(self.result_box)
        result_layout.setContentsMargins(0, 4, 0, 0)
        result_layout.setSpacing(2)
        self.lbl_result = QLabel("-")
        self.lbl_result.setObjectName("resultLabel")
        self.lbl_result_detail = QLabel("")
        self.lbl_result_detail.setObjectName("resultDetail")
        result_layout.addWidget(self.lbl_result)
        result_layout.addWidget(self.lbl_result_detail)

        metrics = QGridLayout()
        metrics.setContentsMargins(0, 10, 0, 0)
        metrics.setHorizontalSpacing(12)
        metrics.setVerticalSpacing(4)
        self.lbl_conf = QLabel("-")
        self.lbl_time = QLabel("-")
        self.lbl_boxes = QLabel("-")
        for row, (name, value) in enumerate(
            (("Confidence", self.lbl_conf), ("Processing time", self.lbl_time), ("Detections", self.lbl_boxes))
        ):
            name_label = QLabel(name)
            name_label.setObjectName("muted")
            value.setObjectName("metricValue")
            metrics.addWidget(name_label, row, 0)
            metrics.addWidget(value, row, 1, alignment=Qt.AlignmentFlag.AlignRight)
        result_layout.addLayout(metrics)

        self.image_panel = QWidget()
        panel_layout = QVBoxLayout(self.image_panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(4)
        panel_layout.addWidget(self.method_box)
        panel_layout.addWidget(self.image_box)
        panel_layout.addSpacing(10)
        panel_layout.addWidget(self.btn_run)
        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFrameShape(QFrame.Shape.HLine)
        panel_layout.addSpacing(14)
        panel_layout.addWidget(divider)
        panel_layout.addWidget(self.result_box)
        layout.addWidget(self.image_panel)

        layout.addStretch(1)
        self.hint = QLabel("Ctrl+O  Select image\nCtrl+R  Run recognition")
        self.hint.setObjectName("muted")
        layout.addWidget(self.hint)
        return sidebar

    def _build_image_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)

        panes = QHBoxLayout()
        panes.setSpacing(12)
        self.view_input = ImageView("No input image")
        self.view_output = ImageView("No result yet")
        self.lbl_output_title = QLabel("Output")
        for title_label, view in ((QLabel("Input"), self.view_input), (self.lbl_output_title, self.view_output)):
            column = QVBoxLayout()
            column.setSpacing(4)
            title_label.setObjectName("paneTitle")
            column.addWidget(title_label)
            column.addWidget(view, 1)
            panes.addLayout(column, 1)
        layout.addLayout(panes, 1)

        stage_title = QLabel("Processing stages")
        stage_title.setObjectName("paneTitle")
        self.stage_strip = StageStrip()
        self.stage_strip.selected.connect(self._show_stage)
        layout.addWidget(stage_title)
        layout.addWidget(self.stage_strip)
        return tab

    def _build_camera_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        camera_label = QLabel("Camera index")
        self.spin_camera = QSpinBox()
        self.spin_camera.setRange(0, 9)
        self.btn_camera = QPushButton("Start Camera")
        self.btn_camera.setObjectName("primary")
        self.btn_camera.clicked.connect(self._toggle_camera)
        self.btn_snapshot = QPushButton("Save Frame")
        self.btn_snapshot.setEnabled(False)
        self.btn_snapshot.clicked.connect(self._save_snapshot)
        self.lbl_camera_info = QLabel("")
        self.lbl_camera_info.setObjectName("metricValue")
        controls.addWidget(camera_label)
        controls.addWidget(self.spin_camera)
        controls.addWidget(self.btn_camera)
        controls.addWidget(self.btn_snapshot)
        controls.addStretch(1)
        controls.addWidget(self.lbl_camera_info)
        layout.addLayout(controls)


        self.view_camera = ImageView("Camera is off")
        layout.addWidget(self.view_camera, 1)
        return tab

    def _problem(self) -> Problem:
        return self.problem_group.checkedButton().property("key")

    def _method(self) -> Method:
        return self.method_group.checkedButton().property("key")

    def _show_status(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def _update_controls(self) -> None:
        on_camera = self.tabs.currentIndex() == 1 if hasattr(self, "tabs") else False
        self.image_panel.setVisible(not on_camera)
        self.hint.setVisible(not on_camera)
        self.method_box.setEnabled(not self._busy)
        self.image_box.setEnabled(not self._busy)
        self.btn_run.setEnabled(not self._busy and self._image is not None)
        self.problem_box.setEnabled(not self._busy)

    def _load_image(self, path: Path) -> None:
        image = read_image(path)
        if image is None:
            self._show_status(f"Could not read image: {path.name}")
            return
        self._image = image
        self._image_path = path
        h, w = image.shape[:2]
        self.lbl_file.setText(f"{path.name}\n{w} x {h} px")
        self.lbl_file.setToolTip(str(path))
        self.view_input.set_image(image)
        self.view_output.clear_image()
        self.stage_strip.clear()
        self._stages.clear()
        self.lbl_output_title.setText("Output")
        self._reset_result()
        self._show_status(f"Loaded {path.name}")
        self._update_controls()

    def _reset_result(self) -> None:
        self.lbl_result.setText("-")
        self.lbl_result.setProperty("state", "")
        self.lbl_result.style().polish(self.lbl_result)
        self.lbl_result_detail.setText("")
        self.lbl_conf.setText("-")
        self.lbl_time.setText("-")
        self.lbl_boxes.setText("-")

    @Slot()
    def _open_image(self) -> None:
        if self.tabs.currentIndex() != 0 or self._busy:
            return
        start_dir = str(self._image_path.parent) if self._image_path else str(Path("data").resolve())
        path, _ = QFileDialog.getOpenFileName(self, "Select Image", start_dir, IMAGE_FILTER)
        if path:
            self._load_image(Path(path))

    @Slot()
    def _run(self) -> None:
        if self._image is None or self._busy or self.tabs.currentIndex() != 0:
            return
        self._busy = True
        self._update_controls()
        self.request_recognition.emit(self._problem(), self._method(), self._image)

    @Slot(object, str, str)
    def _on_result(self, result: RecognitionResult, problem: str, method: str) -> None:
        self._busy = False
        self._update_controls()
        assert self._image is not None

        if result.label is None:
            self.lbl_result.setText("Not detected")
            self.lbl_result.setProperty("state", "fail")
            self.lbl_result_detail.setText("No object was found in the image")
        else:
            self.lbl_result.setText(result.label)
            self.lbl_result.setProperty("state", "")
            self.lbl_result_detail.setText(describe_label(problem, result.label))  # type: ignore[arg-type]
        self.lbl_result.style().polish(self.lbl_result)
        self.lbl_conf.setText(f"{result.confidence:.3f}" if result.confidence is not None else "-")
        self.lbl_time.setText(f"{result.elapsed_ms:.1f} ms")
        self.lbl_boxes.setText(str(len(result.boxes)) if method == "yolo" else "-")

        if method == "yolo":
            final = draw_boxes(self._image, result)
        else:
            final = result.intermediates.get("card_contour", result.intermediates.get("hand_roi", self._image))

        self._stages = {RESULT_KEY: final, **result.intermediates}
        stages = [(RESULT_KEY, "Final result", final)]
        stages += [(k, STAGE_TITLES.get(k, k.replace("_", " ")), v) for k, v in result.intermediates.items()]
        self.stage_strip.set_stages(stages)
        self._show_stage(RESULT_KEY)
        self.stage_strip.select(RESULT_KEY)

        method_title = "YOLO" if method == "yolo" else "classical method"
        self._show_status(f"Done with {method_title} in {result.elapsed_ms:.1f} ms")

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        self._busy = False
        self._update_controls()
        self._show_status(f"Error: {message}")

    @Slot(str)
    def _show_stage(self, key: str) -> None:
        image = self._stages.get(key)
        if image is None:
            return
        title = "Final result" if key == RESULT_KEY else STAGE_TITLES.get(key, key.replace("_", " "))
        self.lbl_output_title.setText(f"Output - {title}")
        self.view_output.set_image(image)

    def _on_problem_changed(self, button: QRadioButton, checked: bool) -> None:
        if not checked:
            return
        if self._camera is not None:
            self._camera.set_problem(self._problem())
        self._update_controls()

    def _on_tab_changed(self, index: int) -> None:
        if index != 1:
            self._stop_camera()
            self.statusBar().clearMessage()
        elif self._camera is None:
            self.statusBar().clearMessage()
        self._update_controls()

    @Slot()
    def _toggle_camera(self) -> None:
        if self._camera is None:
            self._start_camera()
        else:
            self._stop_camera()

    def _start_camera(self) -> None:
        from objrec.realtime.qt_worker import CameraWorker

        self._camera = CameraWorker(problem=self._problem(), camera_index=self.spin_camera.value())
        self._camera.frame_ready.connect(self._on_frame)
        self._camera.error_occurred.connect(self._on_camera_error)
        self._camera.finished.connect(self._on_camera_finished)
        self._camera.start()
        self.btn_camera.setText("Stop Camera")
        self.btn_camera.setEnabled(False)
        self.spin_camera.setEnabled(False)
        self.lbl_camera_info.setText("")
        self._show_status("Loading YOLO model and opening camera...")

    def _stop_camera(self) -> None:
        if self._camera is None:
            return
        camera = self._camera
        self._camera = None
        camera.stop()
        self._on_camera_finished()

    @Slot(QImage, float, int)
    def _on_frame(self, image: QImage, fps: float, n_boxes: int) -> None:
        self._last_frame = image
        self.view_camera.set_qimage(image)
        self.lbl_camera_info.setText(f"{fps:5.1f} FPS   {n_boxes} detection(s)")
        self.btn_snapshot.setEnabled(True)
        self.btn_camera.setEnabled(True)
        if self._camera is not None and not self.statusBar().currentMessage().startswith("Camera running"):
            self._show_status(f"Camera running ({PROBLEM_LABELS[self._problem()]})")

    @Slot(str)
    def _on_camera_error(self, message: str) -> None:
        self._show_status(message)

    @Slot()
    def _on_camera_finished(self) -> None:
        if self._camera is not None and self._camera.isRunning():
            return
        self._camera = None
        self.btn_camera.setText("Start Camera")
        self.btn_camera.setEnabled(True)
        self.spin_camera.setEnabled(True)
        self.btn_snapshot.setEnabled(self._last_frame is not None)

    @Slot()
    def _save_snapshot(self) -> None:
        if self._last_frame is None:
            return
        out_dir = Path("doc/figures/realtime")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self._problem()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        self._last_frame.save(str(out_path))
        self._show_status(f"Frame saved to {out_path}")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        urls = event.mimeData().urls()
        if self.tabs.currentIndex() == 0 and urls and Path(urls[0].toLocalFile()).suffix.lower() in IMAGE_SUFFIXES:
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        if self._busy:
            return
        self._load_image(Path(event.mimeData().urls()[0].toLocalFile()))

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop_camera()
        self._worker_thread.quit()
        self._worker_thread.wait(3000)
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    app.setStyle("Fusion")
    app.setPalette(build_palette())
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
