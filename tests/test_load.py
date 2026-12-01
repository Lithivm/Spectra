"""解码层契约 —(channels, samples) 形状、声道不被交织拆错、时长不翻倍。

素材由 ``audio_path`` 现场生成：WAV PCM_16 / PCM_24 / FLOAT 与 FLAC 都是 packed
（交织）帧，PyAV 的 ``to_ndarray()`` 对它们返回 ``(1, samples*channels)``。曾经被
当成单声道，结果是双倍时长、右声道消失、播放变速。素材默认右声道反相（R = −L），
拆错立刻暴露。
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("av")

from spectra.backend.load import load_audio  # noqa: E402

SR = 8000


@pytest.mark.parametrize("ext,subtype", [
    (".wav", "PCM_16"),
    (".wav", "PCM_24"),
    (".wav", "FLOAT"),
    (".flac", "PCM_16"),
])
def test_stereo_keeps_channels(audio_path, ext, subtype):
    path = audio_path(seconds=0.1, sr=SR, channels=2, subtype=subtype, ext=ext)

    data, sr, _fmt = load_audio(path)

    assert data.shape == (2, 800), f"{subtype} 解成 {data.shape}"
    assert data.dtype == np.float32
    assert sr == SR
    assert np.allclose(data[0], -data[1], atol=1e-3), "左右声道被混淆"


def test_duration_not_doubled(audio_path):
    path = audio_path(seconds=0.1, sr=SR, channels=2, subtype="PCM_16")

    data, sr, _fmt = load_audio(path)

    assert data.shape[1] / sr == pytest.approx(0.1)


def test_mono_stays_mono(audio_path):
    path = audio_path(seconds=0.1, sr=SR, channels=1, subtype="PCM_16")

    data, _sr, _fmt = load_audio(path)

    assert data.shape == (1, 800)


def test_integer_source_format_reported(audio_path):
    """削波检测靠 source_format 算 LSB 门限，整数量化格式必须报出来。"""
    path = audio_path(seconds=0.1, sr=SR, channels=2, subtype="PCM_16")

    _data, _sr, fmt = load_audio(path)

    assert fmt is not None and fmt.startswith("s"), fmt


def test_float_source_format_is_none(audio_path):
    """float 帧解码后本来就是 float32，没有量化步长可算 → None（走 0.9999 门限）。"""
    path = audio_path(seconds=0.1, sr=SR, channels=2, subtype="FLOAT")

    _data, _sr, fmt = load_audio(path)

    assert fmt is None


def test_three_and_four_channels(audio_path):
    """不只是 2 声道：交织拆分的通道数来自帧布局，不能写死。"""
    sr = SR
    t = np.arange(800) / sr
    base = 0.4 * np.sin(2 * np.pi * 440 * t)
    for ch in (3, 4):
        path = audio_path(sr=sr, subtype="PCM_16",
                          arrays=[base * (i + 1) / ch for i in range(ch)])

        data, _sr, _fmt = load_audio(path)

        assert data.shape == (ch, 800), f"{ch}ch 解成 {data.shape}"
        # 交织拆错会把邻居声道混进来 —— 逐声道对回写入时的幅度
        for i in range(ch):
            assert np.allclose(data[i], base * (i + 1) / ch, atol=1e-3), f"声道 {i} 幅度错"
