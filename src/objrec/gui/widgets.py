from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QWidget,
)


def bgr_to_qimage(image: np.ndarray) -> QImage:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


class ImageView(QLabel):
    def __init__(self, placeholder: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("imageView")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(280, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._placeholder = placeholder
        self._pixmap: QPixmap | None = None
        self.setText(placeholder)

    def set_image(self, image: np.ndarray | None) -> None:
        if image is None:
            self.clear_image()
            return
        self.set_qimage(bgr_to_qimage(image))

    def set_qimage(self, qimage: QImage) -> None:
        self._pixmap = QPixmap.fromImage(qimage)
        self._rescale()

    def clear_image(self) -> None:
        self._pixmap = None
        self.setPixmap(QPixmap())
        self.setText(self._placeholder)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is None:
            return
        target = self.contentsRect().size()
        self.setPixmap(
            self._pixmap.scaled(target, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )


class StageStrip(QScrollArea):
    selected = Signal(str)

    THUMB_HEIGHT = 72

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("stageStrip")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedHeight(self.THUMB_HEIGHT + 58)

        self._container = QWidget()
        self._layout = QHBoxLayout(self._container)
        self._layout.setContentsMargins(6, 6, 6, 6)
        self._layout.setSpacing(6)
        self._layout.addStretch(1)
        self.setWidget(self._container)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QToolButton] = {}

    def clear(self) -> None:
        for button in self._buttons.values():
            self._group.removeButton(button)
            button.deleteLater()
        self._buttons.clear()

    def set_stages(self, stages: list[tuple[str, str, np.ndarray]]) -> None:
        self.clear()
        for key, title, image in stages:
            button = QToolButton()
            button.setObjectName("stageButton")
            button.setCheckable(True)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setText(title)
            button.setToolTip(title)

            h, w = image.shape[:2]
            thumb_w = max(1, int(round(w * self.THUMB_HEIGHT / h)))
            thumb = cv2.resize(image, (thumb_w, self.THUMB_HEIGHT), interpolation=cv2.INTER_AREA)
            button.setIcon(QIcon(QPixmap.fromImage(bgr_to_qimage(thumb))))
            button.setIconSize(QSize(thumb_w, self.THUMB_HEIGHT))
            button.clicked.connect(lambda _checked=False, k=key: self.selected.emit(k))

            self._group.addButton(button)
            self._layout.insertWidget(self._layout.count() - 1, button)
            self._buttons[key] = button

    def select(self, key: str) -> None:
        button = self._buttons.get(key)
        if button is not None:
            button.setChecked(True)
