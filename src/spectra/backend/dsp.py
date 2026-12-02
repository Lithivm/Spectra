"""numpy/scipy DSP primitives — the project's own replacements for librosa.

Why not librosa: every librosa import drags in numba + llvmlite, which is a
114 MB DLL in the frozen build.  The analysis needs a handful of textbook
transforms (STFT, mel filterbank, MFCC, RMS/ZCR/centroid), all of which are
a few numpy lines once the conventions are pinned — and the conventions are
already ours: `scales.py` owns the Slaney mel mapping for both CPU and GPU.

Every function here is written to be **numerically identical to librosa 0.11**
for the same arguments (that is what `tests/test_dsp_parity.py` pins), so the
switch does not move any pixel or any reported number.

Module-level imports: numpy only (see AGENTS.md rule 7).  scipy comes in at
function level.
"""

from __future__ import annotations

import numpy as np

from .scales import hz_to_mel, mel_to_hz

_TINY = 1e-10


def get_window(window, n: int) -> np.ndarray:
    """Window of length *n*; a pre-built array is passed through unchanged.

    Mirrors ``librosa.filters.get_window``: strings/tuples go to
    ``scipy.signal.get_window(..., fftbins=True)`` (periodic, not symmetric),
    arrays are validated for length.
    """
    if isinstance(window, str) or isinstance(window, tuple) or np.isscalar(window):
        from scipy.signal import get_window as _gw
        return _gw(window, n, fftbins=True)
    arr = np.asarray(window)
    if arr.shape[0] != n:
        raise ValueError(f"窗长度 {arr.shape[0]} != {n}")
    return arr


def _pad_center(data: np.ndarray, size: int) -> np.ndarray:
    """Place *data* centred inside a zero array of length *size*."""
    n = data.shape[0]
    if n == size:
        return data
    lpad = (size - n) // 2
    return np.pad(data, (lpad, size - n - lpad))


def frame(y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """(frame_length, n_frames) view of *y* — same framing as librosa."""
    n_frames = 1 + (len(y) - frame_length) // hop_length
    if n_frames <= 0:
        return np.empty((frame_length, 0), dtype=y.dtype)
    strides = (y.strides[0], y.strides[0] * hop_length)
    return np.lib.stride_tricks.as_strided(
        y, shape=(frame_length, n_frames), strides=strides, writeable=False)


def stft(
    y: np.ndarray,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: str | np.ndarray = "hann",
    center: bool = True,
    pad_mode: str = "constant",
) -> np.ndarray:
    """Short-time Fourier transform → (1 + n_fft//2, n_frames) complex.

    Same conventions as ``librosa.stft``: periodic window, ``win_length``
    centred inside ``n_fft`` when shorter, ``center`` pads both ends by
    ``n_fft//2``, dtype follows the input (float32 → complex64).
    """
    from scipy.fft import rfft

    hop = n_fft // 4 if hop_length is None else hop_length
    n_win = n_fft if win_length is None else win_length
    if hop <= 0:
        raise ValueError("hop_length 必须为正")

    # Keep the window in float64: a float32 signal times a float64 window
    # promotes to float64 before the FFT, exactly like librosa.  Computing the
    # FFT in float32 instead shifts every bin by ~1e-5 absolute.
    win = _pad_center(np.asarray(get_window(window, n_win)), n_fft)
    if center:
        pad = n_fft // 2
        y = np.pad(y, (pad, pad), mode=pad_mode)
    frames = frame(y, n_fft, hop)
    spec = rfft(frames * win[:, None], n=n_fft, axis=0)
    return spec.astype(np.complex64 if y.dtype == np.float32 else np.complex128, copy=False)


def fft_frequencies(sr: float, n_fft: int) -> np.ndarray:
    """Bin centre frequencies of an ``n_fft`` rfft → 0..Nyquist."""
    return np.fft.rfftfreq(n_fft, 1.0 / sr)


def frames_to_time(frames, sr: float, hop_length: int) -> np.ndarray:
    """Frame index → seconds."""
    return np.asarray(frames) * hop_length / float(sr)


def mel_frequencies(n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Evenly spaced points on the Slaney mel axis, converted back to Hz."""
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels)
    return np.array([mel_to_hz(m) for m in mels], dtype=np.float64)


def mel_filter(
    sr: float,
    n_fft: int,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Slaney-normalised triangular mel filterbank → (n_mels, 1 + n_fft//2)."""
    if fmax is None:
        fmax = sr / 2.0
    fftfreqs = fft_frequencies(sr, n_fft)

    # n_mels+2 points: the outer two only bound the first/last triangle
    mel_f = mel_frequencies(n_mels + 2, fmin, fmax)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)

    # Build in float32 exactly like librosa (there "weights" is float32 and
    # every row store rounds), so the filterbank is bit-identical.
    weights = np.zeros((n_mels, len(fftfreqs)), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        np.minimum(lower, upper, out=weights[i])
    np.maximum(weights, 0.0, out=weights)

    # Slaney: normalise each filter by its bandwidth (Hz), not by area
    enorm = 2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights


def melspectrogram(
    y: np.ndarray,
    sr: float,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: str | np.ndarray = "hann",
    center: bool = True,
    pad_mode: str = "constant",
    power: float = 2.0,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Mel power spectrogram → (n_mels, n_frames)."""
    S = stft(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
             window=window, center=center, pad_mode=pad_mode)
    # np.abs(S) ** power (not real**2 + imag**2): librosa takes the magnitude
    # first, and in float32 that rounding difference shows up in the mel bins.
    mag = np.abs(S) ** power
    return mel_filter(sr, n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax) @ mag


def power_to_db(
    S: np.ndarray,
    ref: float | np.ndarray | None = None,
    amin: float = 1e-10,
    top_db: float | None = 80.0,
) -> np.ndarray:
    """Power → dB.  ``ref=None`` means 1.0 (absolute dB); pass ``np.max`` for peak.

    ``top_db`` defaults to 80 like librosa; callers that want the full range
    pass ``top_db=None``.
    """
    S = np.asarray(S)
    if ref is None:
        ref_value = 1.0
    elif callable(ref):
        ref_value = float(ref(S))
    elif np.isscalar(ref):
        ref_value = float(ref)
    else:
        ref_value = float(np.max(ref))
    ref_value = max(amin, ref_value)

    log_spec = 10.0 * np.log10(np.maximum(amin, S))
    log_spec -= 10.0 * np.log10(ref_value)
    if top_db is not None:
        if top_db < 0:
            raise ValueError("top_db 必须非负")
        log_spec = np.maximum(log_spec, log_spec.max() - top_db)
    return log_spec


def mfcc(
    y: np.ndarray,
    sr: float,
    n_mfcc: int = 13,
    n_fft: int = 2048,
    hop_length: int | None = None,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """MFCC — mel power → dB (ref 1.0, 80 dB floor) → orthonormal DCT-II."""
    from scipy.fft import dct

    S = melspectrogram(y, sr, n_fft=n_fft, hop_length=hop_length,
                       n_mels=n_mels, fmin=fmin, fmax=fmax)
    db = power_to_db(S, ref=1.0, amin=1e-10, top_db=80.0)
    return dct(db, type=2, axis=-2, norm="ortho")[:n_mfcc]


def rms(
    y: np.ndarray,
    frame_length: int = 2048,
    hop_length: int | None = None,
    center: bool = True,
    pad_mode: str = "constant",
) -> np.ndarray:
    """Root-mean-square per frame → (n_frames,)."""
    hop = frame_length // 4 if hop_length is None else hop_length
    if center:
        pad = frame_length // 2
        y = np.pad(y, (pad, pad), mode=pad_mode)
    frames = frame(y, frame_length, hop)
    if frames.shape[1] == 0:
        return np.empty(0, dtype=np.float32)
    # librosa's rms has dtype=np.float32 by default and its abs2() casts the
    # *square* to that dtype, so a float64 signal still goes through float32.
    power = np.square(frames, dtype=np.float32)
    return np.sqrt(np.mean(power, axis=0))


def zero_crossing_rate(
    y: np.ndarray,
    frame_length: int = 2048,
    hop_length: int | None = None,
    center: bool = True,
    threshold: float = 1e-10,
) -> np.ndarray:
    """Fraction of zero crossings per frame → (n_frames,).

    Matches librosa exactly, including two details that are easy to get wrong:
    the edges are padded by **edge value** (not zero, unlike stft/rms), and the
    average is over ``frame_length`` slots where the first slot is forced to 0
    (librosa calls ``zero_crossings(..., pad=False)``).
    """
    hop = frame_length // 4 if hop_length is None else hop_length
    if center:
        pad = frame_length // 2
        y = np.pad(y, (pad, pad), mode="edge")
    frames = frame(y, frame_length, hop)
    if frames.shape[1] == 0:
        return np.empty(0, dtype=np.float64)
    if threshold > 0:
        frames = np.where(np.abs(frames) <= threshold, 0, frames)
    signs = np.signbit(frames)
    crossings = np.empty(frames.shape, dtype=bool)
    crossings[0] = False
    crossings[1:] = signs[1:] != signs[:-1]
    return np.mean(crossings, axis=0, dtype=np.float64)


def spectral_centroid(
    y: np.ndarray,
    sr: float,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: str | np.ndarray = "hann",
) -> np.ndarray:
    """Magnitude-weighted mean frequency per frame → (n_frames,)."""
    S = np.abs(stft(y, n_fft=n_fft, hop_length=hop_length,
                    win_length=win_length, window=window))
    freqs = fft_frequencies(sr, n_fft)
    total = S.sum(axis=0)
    weighted = (freqs[:, None] * S).sum(axis=0)
    return np.where(total > 0, weighted / np.maximum(total, _TINY), 0.0)
