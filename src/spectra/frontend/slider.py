"""Playback slider — self-drawn seek bar aligned with the spectrogram.

Separate module: it paints itself (no stylesheet inheritance) and its only
inputs are the value range and the visible spectrogram window, so it can be
exercised without a MainWindow.
"""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QWidget

from spectra.frontend.anim import FloatAnim
from spectra.frontend.styles import ACCENT, BORDER_MID, SIDE


class _PlaybackSlider(QWidget):
    """Custom playback progress bar with a draggable handle.

    Spans the full grid row; the track is drawn with SIDE margins so it
    aligns exactly with the spectrogram between Y-axis and colorbar.
    """
    sliderPressed = pyqtSignal()
    sliderReleased = pyqtSignal()
    valueChanged = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 0       # 0–1000
        self._maximum = 1000
        self._dragging = False
        self.setMouseTracking(True)
        self._hover = False
        self._hover_grow = 0.0  # 0..1 handle grow animation
        self._grow_anim: FloatAnim | None = None
        self._view_t0 = 0.0   # spectrogram zoom range (fraction of duration)
        self._view_t1 = 1.0

    def setRange(self, minimum: int, maximum: int) -> None:
        self._maximum = maximum

    def setValue(self, value: int) -> None:
        if self._value != value and not self._dragging:
            self._value = max(0, min(self._maximum, value))
            self.update()

    def set_view_range(self, t0: float, t1: float) -> None:
        """Update the spectrogram zoom range (0–1 fractions of duration)."""
        self._view_t0 = t0
        self._view_t1 = t1
        self.update()

    def value(self) -> int:
        return self._value

    def sizeHint(self):
        return QSize(100, 20)

    def enterEvent(self, event) -> None:
        self._hover = True
        self._sync_grow()

    def leaveEvent(self, event) -> None:
        self._hover = False
        self._sync_grow()

    def _sync_grow(self) -> None:
        """Handle hover/drag grow 0→1 (120ms)."""
        target = 1.0 if (self._hover or self._dragging) else 0.0

        def tick(v):
            self._hover_grow = v
            self.update()

        if self._grow_anim is None:
            self._grow_anim = FloatAnim(120, tick)
        self._grow_anim.start_from(self._hover_grow, target)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._sync_grow()
            self._update_from_mouse(event.position().x())
            self.sliderPressed.emit()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._update_from_mouse(event.position().x())

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._sync_grow()
            self._update_from_mouse(event.position().x())
            self.sliderReleased.emit()

    def _update_from_mouse(self, x: float) -> None:
        pad = SIDE
        w = self.width() - 2 * pad  # track width
        if w <= 0:
            return
        ratio = max(0.0, min(1.0, (x - pad) / w))
        new_val = int(ratio * self._maximum)
        if new_val != self._value:
            self._value = new_val
            self.valueChanged.emit(new_val)
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pad = SIDE
        w = self.width() - 2 * pad  # track width = spectrogram width
        h = self.height()
        cy = h // 2

        # Track
        track_h = 4
        track_rect = QRectF(pad, cy - track_h // 2, w, track_h)
        painter.setBrush(QColor(BORDER_MID))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(track_rect, 2, 2)

        # Zoom indicator — highlight the visible spectrogram range
        if self._view_t0 > 0.0 or self._view_t1 < 1.0:
            zl = pad + int(w * self._view_t0)
            zr = pad + int(w * self._view_t1)
            zoom_rect = QRectF(zl, cy - track_h // 2, max(zr - zl, 1), track_h)
            painter.setBrush(QColor(BORDER_MID).lighter(140))
            painter.drawRoundedRect(zoom_rect, 2, 2)

        # Progress fill
        if self._maximum > 0:
            fill_w = int(w * self._value / self._maximum)
            fill_rect = QRectF(pad, cy - track_h // 2, fill_w, track_h)
            painter.setBrush(QColor(ACCENT))
            painter.drawRoundedRect(fill_rect, 2, 2)

        # Handle
        if self._maximum > 0:
            handle_x = pad + int(w * self._value / self._maximum)
            handle_r = 4 + 2 * self._hover_grow
            painter.setBrush(QColor(ACCENT))
            painter.drawEllipse(QPointF(handle_x, cy), handle_r, handle_r)

        painter.end()
