"""解码层契约 —(channels, samples) 形状、声道不被交织拆错、时长不翻倍。

素材现场生成：WAV PCM_16 / PCM_24 / FLOAT 与 FLAC 都是 packed（交织）帧，
PyAV 的 ``to_ndarray()`` 对它们返回 ``(1, samples*channels)``。曾经被当成单声道，
结果是双倍时长、右声道消失、播放变速。右声道取反相，拆错立刻暴露。
"""

from __future__ import annotations

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("av")

from spectra.backend.load import load_audio  # noqa: E402

SR = 8000
N = 800          # 0.1 s


def _stereo(n: int = N, sr: int = SR) -> np.ndarray:
    t = np.arange(n) / sr
    left = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return np.stack([left, -left], axis=1)     # L = −R


@pytest.mark.parametrize("ext,subtype", [
    (".wav", "PCM_16"),
    (".wav", "PCM_24"),
    (".wav", "FLOAT"),
    (".flac", "PCM_16"),
])
def test_stereo_keeps_channels(tmp_path, ext, subtype):
    path = tmp_path / f"stereo_{subtype}{ext}"
    sf.write(path, _stereo(), SR, subtype=subtype)

    data, sr, _fmt = load_audio(path)

    assert data.shape == (2, N), f"{subtype} 解成 {data.shape}"
    assert data.dtype == np.float32
    assert sr == SR
    assert np.allclose(data[0], -data[1], atol=1e-3), "左右声道被混淆"


def test_duration_not_doubled(tmp_path):
    path = tmp_path / "stereo.wav"
    sf.write(path, _stereo(), SR, subtype="PCM_16")

    data, sr, _fmt = load_audio(path)

    assert data.shape[1] / sr == pytest.approx(N / SR)


def test_mono_stays_mono(tmp_path):
    path = tmp_path / "mono.wav"
    sf.write(path, _stereo()[:, 0], SR, subtype="PCM_16")

    data, _sr, _fmt = load_audio(path)

    assert data.shape == (1, N)


def test_integer_source_format_reported(tmp_path):
    """削波检测靠 source_format 算 LSB 门限，整数量化格式必须报出来。"""
    path = tmp_path / "s16.wav"
    sf.write(path, _stereo(), SR, subtype="PCM_16")

    _data, _sr, fmt = load_audio(path)

    assert fmt is not None and fmt.startswith("s"), fmt


def test_float_source_format_is_none(tmp_path):
    """float 帧解码后本来就是 float32，没有量化步长可算 → None（走 0.9999 门限）。"""
    path = tmp_path / "f32.wav"
    sf.write(path, _stereo(), SR, subtype="FLOAT")

    _data, _sr, fmt = load_audio(path)

    assert fmt is None


def test_three_and_four_channels(tmp_path):
    """不只是 2 声道：交织拆分的通道数来自帧布局，不能写死。"""
    t = np.arange(N) / SR
    base = 0.4 * np.sin(2 * np.pi * 440 * t)
    for ch in (3, 4):
        audio = np.stack([base * (i + 1) / ch for i in range(ch)], axis=1)
        path = tmp_path / f"ch{ch}.wav"
        sf.write(path, audio, SR, subtype="PCM_16")

        data, _sr, _fmt = load_audio(path)

        assert data.shape == (ch, N), f"{ch}ch 解成 {data.shape}"
        # 交织拆错会把邻居声道混进来 —— 逐声道对回写入时的幅度
        for i in range(ch):
            assert np.allclose(data[i], base * (i + 1) / ch, atol=1e-3), f"声道 {i} 幅度错"
