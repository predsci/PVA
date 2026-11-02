"""The About window (:class:`AboutDialog`).

Pyvista-free.  Mirrors the startup splash: the logo, app name, version
and copyright line are painted by
:func:`~_pva.views.splash.paint_logo` and
:func:`~_pva.views.splash.paint_identity`, so the two cannot drift.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QPaintEvent
from PySide6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from .branding import APP_NAME
from .splash import paint_identity, paint_logo
from .style import METRICS

__all__ = ["AboutDialog"]


class AboutDialog(QDialog):
    """A titled, fixed-size window showing the logo, app name, version
    and copyright line, with a Close button.  Escape closes it; it
    deletes itself on close."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setFixedSize(int(METRICS["splash_width"]), int(METRICS["splash_height"]))

        margin = int(float(METRICS["splash_pad"]) / 2.0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(margin, margin, margin, margin)
        layout.addStretch(1)
        row = QHBoxLayout()
        row.addStretch(1)
        self.close_button = QPushButton("Close")
        self.close_button.setDefault(True)
        self.close_button.clicked.connect(self.reject)
        row.addWidget(self.close_button)
        row.addStretch(1)
        layout.addLayout(row)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt API)
        """Paint the logo, name, version and copyright over the window
        background."""
        super().paintEvent(event)
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            width = float(self.width())
            y = paint_logo(painter, width)
            paint_identity(painter, width, y)
        finally:
            painter.end()
