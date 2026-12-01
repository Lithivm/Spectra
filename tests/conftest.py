"""Shared test media factories.

素材一律现场生成：不再往仓库里放二进制 fixture。单一素材（曾经只有
`tests/assets/silence.wav`，单声道 0.5 s）正是两个 P0 缺陷逃过 CI 的原因 ——
解码层的声道契约、长文件的降采样分支都被它盖住了。

用法：

    def test_x(audio_path):
        p = audio_path(channels=2, subtype="PCM_16")     # → tmp Path
        data, sr, fmt = load_audio(p)
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def audio_path(tmp_path):
    """生成真实音频文件，返回 Path。参数都带默认值，按需覆盖。

    ``left``/``right`` 可以显式给波形；不给就生成反相立体声正弦
    （``R = -L``）—— 交织解包一错，左右立刻就串。
    """
    sf = pytest.importorskip("soundfile")

    counter = {"n": 0}

    def _make(seconds: float = 0.1, sr: int = 8000, channels: int = 2,
              subtype: str = "PCM_16", ext: str = ".wav",
              freq: float = 440.0, amplitude: float = 0.5,
              left: np.ndarray | None = None,
              right: np.ndarray | None = None,
              arrays: list[np.ndarray] | None = None) -> "object":
        counter["n"] += 1
        n = int(round(seconds * sr))
        if arrays is not None:                       # 任意声道布局（3/4 声道用）
            n = len(arrays[0])
            audio = np.stack([np.asarray(a, dtype=np.float32) for a in arrays], axis=1)
            path = tmp_path / f"audio_{counter['n']}{ext}"
            sf.write(path, audio, sr, subtype=subtype)
            return path
        if left is None:
            t = np.arange(n) / sr
            left = (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        else:
            n = len(left)
        if channels == 1:
            audio = np.asarray(left, dtype=np.float32)
        else:
            cols = [np.asarray(left, dtype=np.float32)]
            cols.append(np.asarray(right, dtype=np.float32) if right is not None
                        else -np.asarray(left, dtype=np.float32))
            while len(cols) < channels:
                cols.append(cols[len(cols) - 2])
            audio = np.stack(cols[:channels], axis=1)

        path = tmp_path / f"audio_{counter['n']}{ext}"
        sf.write(path, audio, sr, subtype=subtype)
        return path

    return _make


@pytest.fixture
def tagged_audio_path(audio_path):
    """生成带标签的 FLAC（mutagen 可写），用于元数据解析测试。"""
    mutagen_flac = pytest.importorskip("mutagen.flac")

    def _make(tags: dict[str, str] | None = None, seconds: float = 0.1, sr: int = 8000):
        path = audio_path(seconds=seconds, sr=sr, channels=1, subtype="PCM_16", ext=".flac")
        audio = mutagen_flac.FLAC(str(path))
        for key, value in (tags or {}).items():
            audio[key] = value
        audio.save()
        return path

    return _make
