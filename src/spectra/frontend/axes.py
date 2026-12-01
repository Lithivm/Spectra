"""Axis and colorbar widgets painted around the GL spectrogram.

Moved out of spectrogram_widget.py: these are plain QPainter widgets that receive
the view window as arguments — they never touch GL state, the texture, or zoom
animation. Colorbar gradient/ticks and axis label placement live here so the
renderer module stays about rendering.

Alignment contract: every widget uses ``pad_top = pad_bot = 0`` and the side
margins from ``styles.SIDE``; the grid relies on that to line the axes up with
the spectrogram and the playback slider.
"""

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import QWidget

from spectra.backend import scales
from spectra.frontend.styles import (
    AXIS_TEXT, AXIS_TICK, COLORBAR_BORDER, FS_SM, FS_XS, SIDE,
)
from spectra.frontend.fonts import ui_font


class _YAxisWidget(QWidget):
    """Frequency axis (left). Paints labels + short tick marks."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._freqs: np.ndarray | None = None
        self._yscale_mode = "linear"
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_data(self, freqs, yscale_mode: str = "linear",
                 view_f0: float = 0.0, view_f1: float = 1.0) -> None:
        self._freqs = np.asarray(freqs) if freqs is not None else None
        self._yscale_mode = yscale_mode
        self._view_f0 = view_f0
        self._view_f1 = view_f1
        self.update()

    def paintEvent(self, event) -> None:
        if self._freqs is None or len(self._freqs) == 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        pad_top, pad_bot = 0, 0
        h_eff = h - pad_top - pad_bot

        font = ui_font(FS_XS)
        font.setPixelSize(FS_XS)
        painter.setFont(font)

        nyquist = float(self._freqs[-1])
        _ALL_TICKS = [
            0, 20, 50, 100, 200, 500, 1000, 2000, 5000,
            10000, 16000, 20000, 22050, 24000, 32000,
            40000, 44100, 48000, 64000, 80000, 88200, 96000,
        ]
        candidates = [t for t in _ALL_TICKS if t == 0 or t <= nyquist * 1.01]
        MAX_TICKS = 11
        if len(candidates) <= MAX_TICKS:
            visible_ticks = candidates
        else:
            inner = candidates[1:-1]
            n_inner = MAX_TICKS - 2
            step = len(inner) / n_inner
            sampled = [inner[min(int(i * step), len(inner) - 1)] for i in range(n_inner)]
            visible_ticks = [candidates[0]] + sampled + [candidates[-1]]

        f_min = max(float(self._freqs[0]), 1.0)
        f_max = float(self._freqs[-1])
        view_range = self._view_f1 - self._view_f0

        last_y = None
        for tick in visible_ticks:
            if tick > nyquist * 1.02:
                continue

            if self._yscale_mode == "log":
                frac = 0.0 if tick == 0 else (
                    (np.log10(max(tick, 1.0)) - np.log10(f_min)) /
                    (np.log10(f_max) - np.log10(f_min))
                )
            elif self._yscale_mode == "mel":
                # Slaney（与 shader 的 u_scale_mode == 2 同一口径，见 backend.scales）
                frac = 0.0 if tick == 0 else scales.mel_frac(max(tick, 1.0), f_min, f_max)
            else:
                frac = (tick - f_min) / (f_max - f_min) if f_max > f_min else 0.5

            # Map through view window: skip ticks outside visible range
            if view_range < 1.0:
                view_frac = (frac - self._view_f0) / view_range
                if view_frac < -0.01 or view_frac > 1.01:
                    continue
                frac = view_frac

            frac = max(0.0, min(1.0, frac))
            y = int(pad_top + h_eff - frac * h_eff)

            if last_y is not None and abs(y - last_y) < 15:
                continue
            last_y = y

            # Tick mark (right edge, shorter)
            painter.setPen(QColor(AXIS_TICK))
            painter.drawLine(QPointF(w - 4, y), QPointF(w, y))

            # Label
            if tick == 0:
                label = "0"
            elif tick >= 1000:
                label = f"{tick / 1000:.0f}k" if tick % 1000 == 0 else f"{tick / 1000:.1f}k"
            else:
                label = f"{tick}"
            painter.setPen(QColor(AXIS_TEXT))
            # Keep label within widget bounds at edges
            label_h = 14
            ly = max(0, min(y - label_h // 2, h - label_h))
            painter.drawText(
                QRectF(1, ly, w - 7, label_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

        painter.end()
class _XAxisWidget(QWidget):
    """Time axis (bottom). Paints labels + short tick marks."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._duration = 0.0
        self._view_t0 = 0.0
        self._view_t1 = 1.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_data(self, duration: float, view_t0: float = 0.0, view_t1: float = 1.0) -> None:
        self._duration = duration
        self._view_t0 = view_t0
        self._view_t1 = view_t1
        self.update()

    def paintEvent(self, event) -> None:
        if self._duration <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        left, right = SIDE, w - SIDE
        rw = right - left
        if rw <= 0:
            return

        font = ui_font(FS_XS)
        font.setPixelSize(FS_SM)
        painter.setFont(font)

        t_start = self._view_t0 * self._duration
        t_end = self._view_t1 * self._duration
        span = t_end - t_start

        # Generate round-minute (or round-second for short audio) ticks
        MIN_GAP = 65  # minimum pixel gap between ticks
        max_ticks = max(2, rw // MIN_GAP)

        ticks: list[float] = []
        if span <= 0:
            pass
        elif span <= 10:
            # Short audio: round-second ticks
            step = max(1, int(span / max_ticks))
            for s_sec in [1, 2, 5, 10, 15, 30]:
                if span / s_sec <= max_ticks:
                    step = s_sec
                    break
            t = math.ceil(t_start / step) * step
            while t < t_end - 0.01:
                ticks.append(t)
                t += step
        else:
            # Longer audio: round-minute ticks only
            step = max(1, int(span / 60 / max_ticks))
            for s_min in [1, 2, 5, 10, 15, 30, 60]:
                if span / 60 / s_min <= max_ticks:
                    step = s_min
                    break
            t = math.ceil(t_start / (step * 60)) * (step * 60)
            while t < t_end - 0.5:
                ticks.append(t)
                t += step * 60

        # Always include start and end
        all_ticks = [t_start] + ticks + [t_end]

        def _fmt_time(seconds: float) -> str:
            """Format time as M:SS or H:MM:SS."""
            if seconds < 0:
                seconds = 0.0
            total = int(round(seconds))
            h_part = total // 3600
            m_part = (total % 3600) // 60
            s_part = total % 60
            if h_part > 0:
                return f"{h_part}:{m_part:02d}:{s_part:02d}"
            return f"{m_part}:{s_part:02d}"

        for t in all_ticks:
            frac = (t - t_start) / span if span > 0 else 0
            x = left + int(frac * rw)

            # Tick mark (top edge)
            painter.setPen(QColor(AXIS_TICK))
            painter.drawLine(QPointF(x, 0), QPointF(x, 5))

            # Label
            painter.setPen(QColor(AXIS_TEXT))
            painter.drawText(
                QRectF(x - 35, 5, 70, h - 5),
                Qt.AlignmentFlag.AlignCenter, _fmt_time(t),
            )

        painter.end()
class _ColorBarWidget(QWidget):
    """dB colorbar (right). Paints gradient + tick marks + dB labels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lut: np.ndarray = np.zeros((256, 4), dtype=np.uint8)
        self._bar_img: QImage | None = None
        self._use_curve: bool = False
        self._curve_power: float = 1.0
        self._curve_lo: float = 0.0
        self._curve_span: float = 1.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_data(self, lut_np: np.ndarray, use_curve: bool = False,
                 curve_power: float = 1.0, curve_lo: float = 0.0,
                 curve_span: float = 1.0) -> None:
        self._lut = np.ascontiguousarray(lut_np[:, :4]) if lut_np is not None else np.zeros((256, 4), dtype=np.uint8)
        self._use_curve = use_curve
        self._curve_power = curve_power
        self._curve_lo = curve_lo
        self._curve_span = curve_span
        self._bar_img = None
        self.update()

    def _brightness_curve(self, t: float) -> float:
        """Brightness curve — matches shader: pow then clamp remap."""
        t = t ** self._curve_power
        return max(0.0, min(1.0, (t - self._curve_lo) / self._curve_span))

    def _build_bar_image(self) -> None:
        """Build a vertical 1-pixel-wide gradient image — top = 0 dB, bottom = -120 dB."""
        lut = self._lut
        n_lut = len(lut)
        img = QImage(1, n_lut, QImage.Format.Format_RGBA8888)
        for i in range(n_lut):
            t = i / max(n_lut - 1, 1)
            if self._use_curve:
                t = self._brightness_curve(t)
            idx = int(round(t * (n_lut - 1)))
            idx = max(0, min(idx, n_lut - 1))
            r, g, b, a = int(lut[idx][0]), int(lut[idx][1]), int(lut[idx][2]), int(lut[idx][3])
            # Row 0 = top = 0 dB (lut[-1]), row n_lut-1 = bottom = -120 dB (lut[0])
            img.setPixelColor(0, n_lut - 1 - i, QColor(r, g, b, a))
        self._bar_img = img

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        pad_top = 0
        pad_bot = 0
        h_eff = h - pad_top - pad_bot
        if h_eff <= 0:
            painter.end()
            return

        bar_x = 2
        bar_w = 7

        # Gradient bar — use scaled QImage instead of per-pixel fillRect
        if self._bar_img is None:
            self._build_bar_image()
        painter.drawImage(QRectF(bar_x, pad_top, bar_w, h_eff),
                          self._bar_img,
                          QRectF(0, 0, 1, self._bar_img.height()))

        # Border
        painter.setPen(QColor(COLORBAR_BORDER))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(bar_x, pad_top, bar_w, h_eff)

        # dB ticks
        font = ui_font(FS_XS)
        font.setPixelSize(FS_XS)
        painter.setFont(font)
        DB_MIN_V = -120.0
        DB_MAX_V = 0.0
        db_ticks = [0, -20, -40, -60, -80, -100, -120]

        for db_val in db_ticks:
            frac = (db_val - DB_MAX_V) / (DB_MIN_V - DB_MAX_V)
            y = int(pad_top + frac * h_eff)
            painter.setPen(QColor(AXIS_TICK))
            painter.drawLine(QPointF(bar_x + bar_w, y), QPointF(bar_x + bar_w + 3, y))
            painter.setPen(QColor(AXIS_TEXT))
            # Keep label within widget bounds at edges
            label_h = 14
            ly = max(0, min(y - label_h // 2, h - label_h))
            painter.drawText(
                QRectF(bar_x + bar_w + 4, ly, w - bar_x - bar_w - 4, label_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"{db_val}",
            )

        painter.end()
