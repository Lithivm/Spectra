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


def test_common_tags_mapped_to_english_keys(tagged_audio_path):
    """键名是对外契约（UI 与 batch.csv 都按它取值）。显示名走 tag_label()。"""
    path = tagged_audio_path({
        "title": "夜曲", "artist": "肖邦", "album": "Nocturnes",
        "date": "2020", "genre": "Classical", "tracknumber": "3",
    })

    md = get_metadata(path)

    assert md["title"] == "夜曲"
    assert md["artist"] == "肖邦"
    assert md["album"] == "Nocturnes"
    assert md["year"] == "2020"
    assert md["genre"] == "Classical"
    assert md["track"] == "3"


def test_missing_tags_are_absent_not_blank(tagged_audio_path):
    """缺的标签不写进字典 —— 面板才不会显示一堆空行。"""
    md = get_metadata(tagged_audio_path({"title": "only title"}))

    assert md["title"] == "only title"
    for key in ("artist", "album", "year", "genre"):
        assert key not in md


def test_non_audio_file_returns_empty(tmp_path):
    """解不出容器 → 空字典（mutagen 返回 None），不抛。"""
    path = tmp_path / "junk.flac"
    path.write_bytes(b"not audio at all")

    assert get_metadata(path) == {}


def test_every_mapped_key_has_a_display_label():
    """_MAPS 里出现新键而忘了给显示名，UI 会直接显示英文键名 —— 这里提前拦。"""
    from spectra.backend.metadata import _MAPS, TAG_LABELS

    mapped = {v for fmt in _MAPS.values() for v in fmt.values()}
    assert mapped <= set(TAG_LABELS), f"缺少显示名: {mapped - set(TAG_LABELS)}"


def test_tag_label_falls_back_to_the_key():
    from spectra.backend.metadata import tag_label
    assert tag_label("title") == ("标题", "Title")
    assert tag_label("brand_new_key") == ("brand_new_key", "brand_new_key")
