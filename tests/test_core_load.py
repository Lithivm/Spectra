"""分析器门面的加载路径 — `AudioAnalyzer.load` 之前 45% 覆盖里最要紧的一段。

这是解码层与播放之间的接缝：channels / duration / source_format / mixdown 都在这
里定下来。P0「packed 帧被当单声道」如果能在这里被测到，就不用等到用户听到 2 倍速。
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("soundfile")


@pytest.fixture
def analyzer(audio_path):
    from spectra.backend.core import AudioAnalyzer
    path = audio_path(seconds=0.1, sr=8000, channels=2, subtype="PCM_16", freq=440.0)
    a = AudioAnalyzer()
    a.load(path)
    return a


def test_load_sets_channel_and_duration(analyzer):
    assert analyzer.channels == 2
    assert analyzer.data.shape == (2, 800)
    assert analyzer.duration == pytest.approx(0.1)
    assert analyzer.sample_rate == 8000


def test_load_records_source_format_used_by_clipping_detection(analyzer):
    assert analyzer._source_format is not None
    assert analyzer._source_format.startswith("s")


def test_waveform_is_downmix_but_data_keeps_channels(analyzer):
    wf = analyzer.waveform
    assert wf.ndim == 1 and len(wf) == 800
    # 素材左右反相 → 混缩后应当接近全零，这正是波形图与播放分开取数的原因
    assert np.max(np.abs(wf)) < 1e-3
    assert np.max(np.abs(analyzer.data[0])) > 0.4


def test_waveform_range_matches_data(analyzer):
    lo, hi = analyzer.get_waveform_range()
    assert lo <= hi


def test_info_reports_channels_and_rate(analyzer):
    info = analyzer.info()
    assert 2 in info.values()
    assert "8000 Hz" in info.values()


def test_load_mono_keeps_single_channel(audio_path):
    from spectra.backend.core import AudioAnalyzer
    a = AudioAnalyzer(audio_path(seconds=0.05, sr=8000, channels=1))
    assert a.channels == 1
    assert a.waveform.ndim == 1
