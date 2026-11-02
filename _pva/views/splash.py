"""The startup splash screen (:class:`PvaSplash`).

Pyvista-free (only ``PySide6`` and :mod:`.style` / :mod:`.branding`) --
built and shown before ``_pva.app`` (and pyvista/VTK) import, so the
window appears instantly with the logo, app name, version, copyright, and
an animated "Loading..." line while the heavy import chain runs in the
background (:func:`_pva.run.import_in_background`).
"""

from __future__ import annotations

from PySide6.QtCore import QEventLoop, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QApplication, QSplashScreen, QWidget

from .branding import APP_NAME, COPYRIGHT_LINE, app_version, logo_pixmap
from .style import APP, CHROME, FONTS, METRICS

__all__ = ["PvaSplash", "paint_identity", "paint_logo"]

#: The widest variant of the loading line (three dots) -- the loading
#: text's fixed-width rect is sized to this so the animation never
#: shifts the whole line as ``self._dots`` grows/wraps.
_LOADING_TEXT_MAX = "Loading..."

#: :meth:`PvaSplash.start`'s event-pump slice, ms -- how long each
#: ``processEvents`` call is allowed to block while waiting for the
#: first paint. Not a visual value, so not a style key.
_PUMP_SLICE_MS = 50

#: :meth:`PvaSplash.start`'s total cap on waiting for the first paint,
#: ms -- a safety valve in case the platform never delivers one. Not a
#: visual value, so not a style key.
_FIRST_PAINT_WAIT_MS = 250


def paint_logo(painter: QPainter, width: float) -> float:
    """Draw the logo centered in ``width`` at the top padding and
    return the y just below it (plus the line gap).  A missing logo
    draws nothing but still advances.  Shared by the splash card and
    the About window."""
    pad = float(METRICS["splash_pad"])
    logo_size = int(METRICS["splash_logo_size"])
    logo = logo_pixmap(logo_size)
    if not logo.isNull():
        x = (width - logo.width()) / 2.0
        painter.drawPixmap(int(x), int(pad), logo)
    return pad + logo_size + pad / 4.0


def paint_identity(painter: QPainter, width: float, y: float) -> float:
    """Paint the app name, ``v<version>`` and the copyright line
    centered in ``width``, starting at ``y``; return the y below the
    copyright line plus the line gap.  Shared by the splash and the
    About window."""
    gap = float(METRICS["splash_pad"]) / 4.0

    title_font = QFont()
    title_font.setBold(bool(FONTS["splash_title_bold"]))
    title_font.setPointSizeF(float(FONTS["splash_title_size"]))
    title_h = QFontMetrics(title_font).height()
    painter.setFont(title_font)
    painter.setPen(QColor(CHROME["text"]))
    painter.drawText(
        QRectF(0.0, y, width, title_h),
        Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
        APP_NAME,
    )
    y += title_h + gap

    version_font = QFont()
    version_font.setPointSizeF(float(FONTS["splash_version_size"]))
    version_h = QFontMetrics(version_font).height()
    painter.setFont(version_font)
    painter.setPen(QColor(CHROME["text_muted"]))
    painter.drawText(
        QRectF(0.0, y, width, version_h),
        Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
        f"v{app_version()}",
    )
    y += version_h + gap
    painter.drawText(
        QRectF(0.0, y, width, version_h),
        Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
        COPYRIGHT_LINE,
    )
    return y + version_h + gap


class PvaSplash(QSplashScreen):
    """The frameless startup splash: logo, app name, version, and an
    animated "Loading..." line, painted from style tokens onto a
    rounded, translucent-background card.
    """

    def __init__(self) -> None:
        width = int(METRICS["splash_width"])
        height = int(METRICS["splash_height"])
        pixmap = self._build_pixmap(width, height)
        super().__init__(pixmap)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._dots = 0
        self._painted = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.tick)

    @staticmethod
    def _build_pixmap(width: int, height: int) -> QPixmap:
        """The static card (fill + border, rounded corners, the logo)
        every :meth:`drawContents` repaint draws its text over."""
        pixmap = QPixmap(width, height)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            radius = float(METRICS["chrome_radius"])
            border_width = float(METRICS["chrome_border_px"])
            # Inset by half the border width: a QPen straddles its
            # path (half inside, half outside), so a border drawn on
            # the pixmap's own edge would have its outer half clipped.
            inset = border_width / 2.0
            rect = QRectF(0.0, 0.0, float(width), float(height)).adjusted(
                inset, inset, -inset, -inset
            )
            path = QPainterPath()
            path.addRoundedRect(rect, radius, radius)
            painter.setPen(QPen(QColor(CHROME["border"]), border_width))
            painter.setBrush(QBrush(QColor(CHROME["window"])))
            painter.drawPath(path)

            paint_logo(painter, float(width))
        finally:
            painter.end()
        return pixmap

    # -- animation -------------------------------------------------------------

    def tick(self) -> None:
        """Advance the "Loading..." dot count (0-3, wrapping) and
        repaint -- Qt's documented safe way to refresh a splash screen
        from inside a synchronous, blocking init (no
        ``processEvents``)."""
        self._dots = (self._dots + 1) % 4
        self.repaint()

    def start(self) -> None:
        """Show the splash, raise it, and start the dot animation, then
        pump events until the splash has actually painted (or
        ``_FIRST_PAINT_WAIT_MS`` has elapsed) before returning -- so the
        caller's next step (the heavy import) only starts once the
        splash is genuinely on screen, instead of racing it."""
        self.show()
        self.raise_()
        self._timer.start(int(APP["splash_tick_ms"]))
        waited_ms = 0
        while not self._painted and waited_ms < _FIRST_PAINT_WAIT_MS:
            QApplication.processEvents(
                QEventLoop.ProcessEventsFlag.AllEvents, _PUMP_SLICE_MS
            )
            waited_ms += _PUMP_SLICE_MS

    def hold_then_finish(self, window: QWidget) -> None:
        """Fixed dwell, then reveal ``window`` and hand off.

        Blocks (via a local, splash-only event loop -- the animation
        keeps ticking) for exactly ``APP["splash_hold_ms"]``, regardless
        of how long the caller's own work (import + window build) took
        before calling this -- the dwell is on top of that, not a
        minimum since :meth:`start`. Once the dwell elapses, the dot
        timer is stopped, ``window`` is shown, and only then is
        :meth:`~PySide6.QtWidgets.QSplashScreen.finish` called: showing
        the window first keeps that handoff instant, since ``finish()``
        waits for its target to become exposed and a window shown just
        before the call is already on its way to being exposed."""
        hold_ms = int(APP["splash_hold_ms"])
        if hold_ms > 0:
            loop = QEventLoop()
            hold = QTimer(self)
            hold.setSingleShot(True)
            hold.setTimerType(Qt.TimerType.PreciseTimer)
            hold.timeout.connect(loop.quit)
            hold.start(hold_ms)
            loop.exec()
        self._timer.stop()
        window.show()
        self.finish(window)

    # -- painting ----------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt API)
        """Record that the splash has actually painted -- :meth:`start`
        polls this flag to know the splash is genuinely on screen
        before letting the caller start the heavy import."""
        self._painted = True
        super().paintEvent(event)

    def drawContents(self, painter: QPainter) -> None:  # noqa: N802 (Qt API)
        """Paint the app name, version, and animated loading line below
        the logo, each centered; the loading line's rect is sized to the
        widest dot count so the line's start position never shifts."""
        width = float(METRICS["splash_width"])
        pad = float(METRICS["splash_pad"])
        logo_size = float(METRICS["splash_logo_size"])
        gap = pad / 4.0

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        y = paint_identity(painter, width, pad + logo_size + gap)

        status_font = QFont()
        status_font.setPointSizeF(float(FONTS["splash_status_size"]))
        metrics = QFontMetrics(status_font)
        status_h = metrics.height()
        max_width = metrics.horizontalAdvance(_LOADING_TEXT_MAX)
        status_rect = QRectF((width - max_width) / 2.0, y, max_width, status_h)
        painter.setFont(status_font)
        painter.setPen(QColor(CHROME["text_secondary"]))
        painter.drawText(
            status_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            "Loading" + "." * self._dots,
        )
