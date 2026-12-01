"""元数据解析 — get_metadata 之前整体 0 覆盖（tag 键打错只会静默丢标签）。

素材由 ``tagged_audio_path`` 现场写 FLAC + mutagen 标签，不提交二进制。
"""

from __future__ import annotations

import pytest

pytest.importorskip("mutagen")

from spectra.backend.metadata import get_metadata  # noqa: E402


def test_base_fields_from_container(tagged_audio_path):
    md = get_metadata(tagged_audio_path({"title": "Track"}))

    assert md["format"] == "FLAC"
    assert md["sample_rate"] == 8000
    assert md["channels"] == 1
    assert md["duration"] == pytest.approx(0.1, abs=1e-3)
    assert md["filename"].endswith(".flac")
    assert md["bitrate"] > 0


def test_common_tags_mapped_to_chinese_keys(tagged_audio_path):
    """UI 与 batch.csv 都按中文键取值，这里的键名一改就是静默空白。"""
    path = tagged_audio_path({
        "title": "夜曲", "artist": "肖邦", "album": "Nocturnes",
        "date": "2020", "genre": "Classical", "tracknumber": "3",
    })

    md = get_metadata(path)

    assert md["标题"] == "夜曲"
    assert md["艺术家"] == "肖邦"
    assert md["专辑"] == "Nocturnes"
    assert md["年份"] == "2020"
    assert md["流派"] == "Classical"
    assert md["音轨"] == "3"


def test_missing_tags_are_absent_not_blank(tagged_audio_path):
    """缺的标签不写进字典 —— 面板才不会显示一堆空行。"""
    md = get_metadata(tagged_audio_path({"title": "only title"}))

    assert md["标题"] == "only title"
    for key in ("艺术家", "专辑", "年份", "流派"):
        assert key not in md


def test_non_audio_file_returns_empty(tmp_path):
    """解不出容器 → 空字典（mutagen 返回 None），不抛。"""
    path = tmp_path / "junk.flac"
    path.write_bytes(b"not audio at all")

    assert get_metadata(path) == {}
