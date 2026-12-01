"""Pure view math for the spectrogram: zoom window, pixel↔axis mapping, dB sampling.

No Qt here on purpose. ``SpectrogramGLWidget`` owns the view state (t0/t1/f0/f1 and
the axis settings) and delegates to these functions, so the mapping rules — the part
users feel directly (wheel zoom anchor, cursor readout) — can be tested without a
GL context or a shown window.

All view fractions are normalised to [0, 1]: time as a fraction of duration,
frequency as a fraction of the full frequency range, regardless of y-scale mode.
"""

from __future__ import annotations

import math

import numpy as np

from spectra.backend import scales

MIN_T_RANGE = 0.005
MIN_F_RANGE = 0.01
ZOOM_PER_STEP = 0.85      # 15% per wheel notch; <1 zooms in
DEFAULT_FREQ_MAX = 22050.0


# ── Zoom window ─────────────────────────────────────────────────────────

def wheel_steps_to_factor(delta: float) -> float:
    """Wheel angle delta → zoom factor (one notch = 120 units = 15%)."""
    return ZOOM_PER_STEP ** (delta / 120.0)


def zoom_range(v0: float, v1: float, factor: float, anchor_ratio: float,
               min_range: float) -> tuple[float, float]:
    """Zoom ``[v0, v1]`` by *factor*, keeping ``anchor_ratio`` of the span in place.

    The range shrinks/grows around the anchor, then slides back inside [0, 1]
    (so zooming in at the very edge keeps the window full rather than empty).
    """
    new_range = max(min_range, min(1.0, (v1 - v0) * factor))
    anchor = v0 + anchor_ratio * (v1 - v0)
    lo = anchor - anchor_ratio * new_range
    hi = lo + new_range
    if lo < 0.0:
        hi -= lo
        lo = 0.0
    if hi > 1.0:
        lo -= hi - 1.0
        hi = 1.0
    return lo, hi


def clamp_view(t0: float, t1: float, f0: float, f1: float,
               min_t: float = MIN_T_RANGE,
               min_f: float = MIN_F_RANGE) -> tuple[float, float, float, float]:
    """Enforce the minimum zoom span, then clamp both windows into [0, 1]."""
    if t1 - t0 < min_t:
        mid = (t0 + t1) / 2.0
        t0, t1 = mid - min_t / 2.0, mid + min_t / 2.0
    if f1 - f0 < min_f:
        mid = (f0 + f1) / 2.0
        f0, f1 = mid - min_f / 2.0, mid + min_f / 2.0
    return (max(0.0, t0), min(1.0, t1), max(0.0, f0), min(1.0, f1))


# ── Pixel ↔ axis ────────────────────────────────────────────────────────

def pixel_to_freq(pixel_y: float, height: int, view_f0: float, view_f1: float,
                  freq_min: float, freq_max: float, mode: str,
                  freqs: np.ndarray | None) -> float:
    """Pixel y → frequency in Hz, through the current y-scale and view window.

    GL convention: pixel 0 is the top (highest frequency), hence the ``1 -``.
    """
    if height <= 0 or freqs is None or len(freqs) < 2:
        return 0.0
    view_ratio = max(0.0, min(1.0, 1.0 - pixel_y / height))
    y_ratio = view_f0 + view_ratio * (view_f1 - view_f0)
    lo, hi = freq_min, freq_max

    # 标量 math 比 numpy 快，这是 hover 热路径
    if mode == "log":
        if lo <= 0:
            lo = 1.0
        return lo * (hi / lo) ** y_ratio
    if mode == "mel":
        m_min = scales.hz_to_mel(lo)
        m_max = scales.hz_to_mel(hi)
        if m_max <= m_min:
            return lo + y_ratio * (hi - lo)
        return scales.mel_to_hz(m_min + y_ratio * (m_max - m_min))
    if mode == "bark":
        bark_min = _bark(lo)
        bark_max = _bark(hi)
        bark = bark_min + y_ratio * (bark_max - bark_min)
        freq = lo + y_ratio * (hi - lo)
        for _ in range(8):                      # Newton–Raphson
            b = _bark(freq)
            d = _bark_slope(freq)
            if d < 1e-12:
                break
            freq = max(lo, min(hi, freq - (b - bark) / d))
        return freq
    return lo + y_ratio * (hi - lo)


def _bark(f: float) -> float:
    return 13.0 * math.atan(0.00076 * f) + 3.5 * math.atan((f / 7500.0) ** 2)


def _bark_slope(f: float) -> float:
    return (13.0 * 0.00076 / (1 + (0.00076 * f) ** 2)
            + 3.5 * 2 * f / 7500 ** 2 / (1 + (f / 7500) ** 2))


def px_to_time(px: float, width: int, duration: float,
               view_t0: float, view_t1: float) -> float:
    """Pixel x → absolute time in seconds through the view window."""
    ratio = max(0.0, min(1.0, px / width)) if width > 0 else 0.0
    return (view_t0 + ratio * (view_t1 - view_t0)) * duration


def time_to_px(secs: float, width: int, duration: float,
               view_t0: float, view_t1: float) -> int:
    """Absolute time in seconds → pixel x through the view window."""
    if duration <= 0:
        return 0
    view_range = view_t1 - view_t0
    if view_range <= 0:
        return 0
    ratio = (secs / duration - view_t0) / view_range
    return int(ratio * width)


# ── dB sampling ─────────────────────────────────────────────────────────

def sample_db(matrix: np.ndarray | None, freqs: np.ndarray | None, duration: float,
              time_s: float, freq_hz: float,
              freq_max: float = DEFAULT_FREQ_MAX) -> float:
    """Read the dB matrix at (time, frequency) — nearest cell, no interpolation."""
    if matrix is None or matrix.size == 0:
        return -120.0
    n_freqs, n_frames = matrix.shape
    t_idx = time_s / duration * (n_frames - 1) if duration > 0 else 0.0
    if freqs is not None and len(freqs) >= 2:
        f_idx = float(np.interp(freq_hz, freqs, np.arange(len(freqs))))
    else:
        f_idx = freq_hz / (freq_max or DEFAULT_FREQ_MAX) * (n_freqs - 1)
    t0 = int(max(0, min(n_frames - 1, t_idx)))
    f0 = int(max(0, min(n_freqs - 1, f_idx)))
    return float(matrix[f0, t0])
