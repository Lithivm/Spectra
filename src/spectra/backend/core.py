"""AudioAnalyzer — audio file loading, analysis, and metadata.

Facade class that composes spectrum analysis (spectrum.py) and quality
analysis (quality.py) mixins.  Module-level FFTW wisdom and STFT cache
live in _state.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectra.lang import t

from .load import load_audio
from .metadata import get_metadata, tag_label

_librosa_ready = False
_librosa_lock = __import__('threading').Lock()


def _ensure_librosa() -> None:
    """One-time lazy setup: import librosa and (on libs that still support it) wire FFTW.

    librosa 1.0 removed ``set_fftlib`` — its FFT backend is no longer swappable. That
    only affects librosa's own STFT calls (multi / mel / mfcc); the hot streaming path
    uses pyfftw directly, so 1.0 just means those slower paths run on numpy/scipy.
    """
    global _librosa_ready
    if _librosa_ready:
        return
    with _librosa_lock:
        if _librosa_ready:
            return
        import warnings
        import librosa
        set_fftlib = getattr(librosa, "set_fftlib", None)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            if set_fftlib is not None:
                import pyfftw.interfaces.scipy_fft as fftw_scipy
                set_fftlib(fftw_scipy)
        _librosa_ready = True


# Mixin imports are safe at module level — with their librosa/pyloudnorm
# imports moved to function-level, importing the modules is now lightweight.
from .spectrum import _SpectrumMixin  # noqa: E402
from .quality import _QualityMixin    # noqa: E402


class AudioAnalyzer(_SpectrumMixin, _QualityMixin):
    """Load and analyze audio files."""

    def __init__(self, filepath: str | Path | None = None):
        self.filepath: Path | None = None
        self.metadata: dict = {}
        self.data: np.ndarray | None = None
        self._first_channel: np.ndarray | None = None
        self._mixdown: np.ndarray | None = None
        self.sample_rate: int = 0
        self.channels: int = 0
        self.duration: float = 0.0
        self._source_format: str | None = None

        if filepath:
            self.load(filepath)

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    def load(self, filepath: str | Path) -> None:
        _ensure_librosa()
        filepath = Path(filepath)
        self.data, self.sample_rate, self._source_format = load_audio(filepath)
        self.channels = self.data.shape[0] if self.data.ndim > 1 else 1
        self.duration = float(self.data.shape[-1]) / self.sample_rate
        self.filepath = filepath
        self.metadata = get_metadata(filepath)
        if self.data.ndim > 1:
            self._first_channel = self.data[0]
            self._mixdown = np.mean(self.data, axis=0)
        else:
            self._first_channel = self.data
            self._mixdown = self.data

    # ------------------------------------------------------------------
    # Waveform
    # ------------------------------------------------------------------
    @property
    def waveform(self) -> np.ndarray:
        if self.data is None:
            raise RuntimeError("未加载音频")
        data = self.data
        if data.ndim > 1:
            return np.mean(data, axis=0)
        return data

    def get_waveform_range(self) -> tuple[float, float]:
        w = self.waveform
        return float(np.min(w)), float(np.max(w))

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------
    def info(self) -> dict:
        info: dict = {
            t("文件名", "Filename"): str(self.filepath.name) if self.filepath else "—",
            t("时长", "Duration"): f"{int(self.duration // 60)}m {int(self.duration % 60)}s",
            t("采样率", "Sample Rate"): f"{self.sample_rate} Hz",
            t("声道", "Channels"): self.channels,
        }
        if self.data is not None:
            dtype = self.data.dtype
            if np.issubdtype(dtype, np.integer):
                info[t("位深", "Bit Depth")] = str(np.iinfo(dtype).bits)
            elif np.issubdtype(dtype, np.floating):
                info[t("位深", "Bit Depth")] = f"{np.finfo(dtype).bits}-bit float"
        if self.metadata:
            for key in ("title", "artist", "album", "year", "genre"):
                if self.metadata.get(key):
                    zh, en = tag_label(key)
                    info[t(zh, en)] = self.metadata[key]
        return info
