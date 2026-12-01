"""ffmpeg 子进程兜底路径 — PyAV 解不开时的最后一道防线（之前 0 覆盖）。

不装 ffmpeg：直接把 `subprocess.run` 换成假进程，喂它应有的 stdout。
这条路径的失败模式很隐蔽 —— 字节数对不上就算错位，所以按字节对齐的断言都留着。
"""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from spectra.backend import load as load_mod


class _FakeCompleted:
    def __init__(self, returncode: int, stdout, stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _interleaved(ch: int, frames: int) -> np.ndarray:
    """生成 (frames, ch) 交织波形：左声道 +0.5、右声道 -0.5。"""
    data = np.zeros((frames, ch), dtype=np.float32)
    data[:, 0] = 0.5
    if ch > 1:
        data[:, 1] = -0.5
    return data


def test_fallback_decodes_when_pyav_fails(tmp_path, monkeypatch):
    path = tmp_path / "weird.wav"
    path.write_bytes(b"RIFF not really")

    ch, frames = 2, 100
    payload = _interleaved(ch, frames).tobytes()

    def fake_run(cmd, **kwargs):
        if cmd[0] == "ffprobe":
            return _FakeCompleted(0, json.dumps({"streams": [{
                "sample_rate": "44100", "channels": str(ch), "sample_fmt": "s16",
            }]}))
        return _FakeCompleted(0, payload)

    monkeypatch.setattr(load_mod, "_decode_with_av", lambda _p: None)
    monkeypatch.setattr(subprocess, "run", fake_run)

    data, sr, fmt = load_mod.load_audio(path)

    assert data.shape == (ch, frames), "交织输出必须转成 (channels, samples)"
    assert sr == 44100
    assert fmt == "s16"
    assert np.allclose(data[0], 0.5) and np.allclose(data[1], -0.5)


def test_fallback_reports_none_source_format_when_probe_fails(tmp_path, monkeypatch):
    path = tmp_path / "weird.wav"
    path.write_bytes(b"RIFF not really")
    def fake_run(cmd, **kwargs):
        if cmd[0] == "ffprobe":
            return _FakeCompleted(1, "")                 # 探测失败 → 用默认 48k/2ch
        return _FakeCompleted(0, _interleaved(2, 50).tobytes())

    monkeypatch.setattr(load_mod, "_decode_with_av", lambda _p: None)
    monkeypatch.setattr(subprocess, "run", fake_run)

    data, sr, fmt = load_mod.load_audio(path)

    assert sr == 48000 and data.shape == (2, 50)
    assert fmt is None


def test_misaligned_pipe_output_is_rejected(tmp_path, monkeypatch):
    """字节数不是 4*channels 的整数倍 → 宁可失败，也不要错位的数据。"""
    path = tmp_path / "weird.wav"
    path.write_bytes(b"RIFF not really")

    def fake_run(cmd, **kwargs):
        if cmd[0] == "ffprobe":
            return _FakeCompleted(0, json.dumps({"streams": [{
                "sample_rate": "44100", "channels": "2", "sample_fmt": "s16",
            }]}))
        return _FakeCompleted(0, b"\x00" * 7)            # 7 不能被 8 整除

    monkeypatch.setattr(load_mod, "_decode_with_av", lambda _p: None)
    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(ValueError):
        load_mod.load_audio(path)


def test_ffmpeg_nonzero_exit_falls_through(tmp_path, monkeypatch):
    path = tmp_path / "weird.wav"
    path.write_bytes(b"RIFF")

    def fake_run(cmd, **kwargs):
        if cmd[0] == "ffprobe":
            return _FakeCompleted(0, json.dumps({"streams": [{}]}))
        return _FakeCompleted(1, b"")

    monkeypatch.setattr(load_mod, "_decode_with_av", lambda _p: None)
    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(ValueError):
        load_mod.load_audio(path)


def test_missing_file_raises_before_decoding(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mod.load_audio(tmp_path / "nope.wav")
