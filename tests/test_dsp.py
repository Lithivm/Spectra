"""Pins for `spectra.backend.dsp` — the librosa-free DSP path.

Every number below was produced by librosa 0.11.0 with the same arguments, at
the moment the project dropped librosa (the implementations were bit-identical
at that point). Freezing them here keeps the regression net without pulling
numba/llvmlite back into the build: if an edit moves one of these, the
spectrogram or readout the user sees moved too.
"""

import numpy as np
import pytest

from spectra.backend import dsp

SR = 8000
N = int(0.25 * SR)


@pytest.fixture(scope="module")
def tone() -> np.ndarray:
    t = np.arange(N) / SR
    return (0.4 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 250 * t)).astype(np.float32)


class TestStft:
    def test_shape_and_dtype(self, tone):
        S = dsp.stft(tone, n_fft=512, hop_length=128)
        assert S.shape == (257, 16)
        assert S.dtype == np.complex64          # float32 in → complex64 out

    def test_reference_bins(self, tone):
        S = dsp.stft(tone, n_fft=512, hop_length=128)
        assert S[0, 0].real == pytest.approx(0.992622614, abs=1e-6)
        assert S[0, 0].imag == pytest.approx(0.0, abs=1e-6)
        assert S[0, 1].real == pytest.approx(0.496311307, abs=1e-6)
        # empty bins stay at (numerical) zero
        assert abs(S[128, 7]) < 1e-6

    def test_float64_path(self, tone):
        S = dsp.stft(tone.astype(np.float64), n_fft=512, hop_length=128)
        assert S.dtype == np.complex128
        assert S[0, 0].real == pytest.approx(0.9926226104603273, abs=1e-12)

    def test_centered_padding_is_zero(self, tone):
        # center=True pads n_fft//2 zeros each side → frame count follows librosa
        assert dsp.stft(tone, n_fft=512, hop_length=128).shape[1] == 1 + N // 128
        # center=False drops the padding
        assert dsp.stft(tone, n_fft=512, hop_length=128, center=False).shape[1] == 1 + (N - 512) // 128

    def test_array_window_is_accepted(self, tone):
        win = np.hanning(512)
        S = dsp.stft(tone, n_fft=512, hop_length=128, window=win)
        assert S.shape == (257, 16)

    def test_win_length_centred_inside_n_fft(self, tone):
        S = dsp.stft(tone, n_fft=512, hop_length=128, win_length=256)
        # Half-length window centred in 512 bins (librosa's pad_center layout);
        # the reference value is what librosa produced for the same call.
        assert S[0, 0].real == pytest.approx(0.99908227, abs=1e-6)


class TestHelpers:
    def test_fft_frequencies(self):
        f = dsp.fft_frequencies(SR, 512)
        assert f.shape == (257,)
        assert f[0] == 0.0 and f[-1] == pytest.approx(SR / 2)

    def test_frames_to_time(self):
        t = dsp.frames_to_time(np.arange(4), SR, 128)
        np.testing.assert_allclose(t, [0.0, 0.016, 0.032, 0.048])

    def test_get_window_periodic(self):
        # fftbins=True → periodic hann, w[0] == 0, symmetric half
        w = dsp.get_window("hann", 8)
        assert w[0] == 0.0
        np.testing.assert_allclose(w, np.hanning(9)[:-1])

    def test_get_window_rejects_wrong_length(self):
        with pytest.raises(ValueError):
            dsp.get_window(np.ones(7), 8)


class TestMel:
    def test_mel_frequencies(self):
        got = dsp.mel_frequencies(8, 50.0, 3800.0)
        np.testing.assert_allclose(got, [
            50.0, 370.644717342, 691.289434684, 1012.383460322,
            1409.141742821, 1961.391635861, 2730.071100955, 3800.0,
        ], rtol=1e-9)

    def test_filterbank_shape_and_normalisation(self):
        bank = dsp.mel_filter(SR, 512, n_mels=16)
        assert bank.shape == (16, 257)
        assert bank.dtype == np.float32
        np.testing.assert_allclose(
            [bank[i].sum() for i in (0, 7, 15)],
            [0.063974954, 0.06398084, 0.06400416], rtol=1e-5)
        assert [int(bank[i].argmax()) for i in (0, 7, 15)] == [9, 71, 222]

    def test_filterbank_is_non_negative(self):
        assert dsp.mel_filter(SR, 512, n_mels=16).min() >= 0.0


class TestFeatureReference:
    """Whole-spectrogram checks: one drift in framing would move these sums."""

    def test_melspectrogram(self, tone):
        M = dsp.melspectrogram(tone, SR, n_mels=16, n_fft=512, hop_length=128,
                               fmax=SR / 2)
        assert M.shape == (16, 16)
        assert M.sum() == pytest.approx(439.981506, rel=1e-5)

    def test_power_to_db_peak(self, tone):
        M = dsp.melspectrogram(tone, SR, n_mels=16, n_fft=512, hop_length=128)
        db = dsp.power_to_db(M, ref=np.max, top_db=None)
        assert db.sum() == pytest.approx(-18883.710938, rel=1e-5)

    def test_power_to_db_floor(self):
        S = np.array([[1.0, 1e-6], [1e-12, 1e-20]])
        db = dsp.power_to_db(S, ref=1.0, top_db=None)
        # amin clips the bottom row at 10*log10(1e-10) = -100 dB
        assert db[1, 1] == pytest.approx(-100.0)
        assert db[0, 1] == pytest.approx(-60.0)

    def test_mfcc(self, tone):
        mf = dsp.mfcc(tone, SR, n_mfcc=5, n_mels=16, n_fft=512, hop_length=128)
        assert mf.shape == (5, 16)
        assert mf.sum() == pytest.approx(-1076.677002, rel=1e-5)
        assert mf[0].mean() == pytest.approx(-167.310318, rel=1e-5)

    def test_rms(self, tone):
        got = dsp.rms(tone, frame_length=512, hop_length=128)
        assert got.shape == (16,)
        assert got.sum() == pytest.approx(4.470939636, rel=1e-6)
        assert got[0] == pytest.approx(0.206155285, rel=1e-6)

    def test_zcr_uses_frame_length_denominator(self, tone):
        got = dsp.zero_crossing_rate(tone, frame_length=512, hop_length=128)
        assert got.shape == (16,)
        assert got.sum() == pytest.approx(3.671875, rel=1e-9)
        # 63/512 = 0.123046875: the first slot is forced to non-crossing and the
        # mean is over frame_length (512), not 511.
        assert got[0] == pytest.approx(0.123046875, rel=1e-9)

    def test_spectral_centroid(self, tone):
        got = dsp.spectral_centroid(tone, SR, n_fft=512, hop_length=128)
        assert got.shape == (16,)
        assert got.sum() == pytest.approx(13978.834677, rel=1e-6)
        assert got[0] == pytest.approx(999.680082, rel=1e-6)


class TestNoLibrosaRegression:
    def test_importing_the_backend_does_not_pull_librosa(self):
        """核心不依赖 librosa —— 否则冻结包又会把 llvmlite（115 MB）拖回来。"""
        import subprocess
        import sys
        from pathlib import Path

        src = Path(__file__).resolve().parent.parent / "src"
        code = (
            "import sys; import spectra.backend.core;"
            "bad=[m for m in sys.modules if m.split('.')[0] in"
            " ('librosa','numba','llvmlite')];"
            "print(','.join(bad))"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, cwd=str(src.parent),
                             env={**__import__("os").environ, "PYTHONPATH": str(src)})
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "", f"backend 拉起了 {out.stdout.strip()}"


class TestEdgeCases:
    def test_shorter_than_frame(self):
        short = np.zeros(16, dtype=np.float32)
        assert dsp.stft(short, n_fft=512, hop_length=128).shape[1] == 1
