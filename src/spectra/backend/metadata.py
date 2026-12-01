"""从音频文件提取元数据，映射为中文键名。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mutagen
import mutagen.mp3
import mutagen.mp4
import mutagen.flac
import mutagen.oggvorbis
import mutagen.asf
import mutagen.wave
import mutagen.monkeysaudio
import mutagen.apev2

logger = logging.getLogger(__name__)

# 各格式常见的帧/键名 → 统一键名（英文常量，见 TAG_LABELS）
# 契约：get_metadata() 只产出这些英文键；显示名由 UI 层经 tag_label() 翻译。
_MAPS: dict[str, dict[str, str]] = {
    "MP3": {
        "TIT2": "title",
        "TPE1": "artist",
        "TALB": "album",
        "TYER": "year",
        "TCON": "genre",
        "TRCK": "track",
        "TPUB": "publisher",
        "TCOM": "composer",
        "TKEY": "key",
        "TSSE": "encoder",
    },
    "MPEG-4": {
        "©art": "artist",
        "©alb": "album",
        "©nam": "title",
        "©day": "year",
        "©cmt": "comment",
        "©gen": "genre",
        "trkn": "track",
        "disk": "disc",
        "©wrt": "composer",
        "©grp": "grouping",
    },
    "OGGVORBIS": {
        "TITLE": "title",
        "ARTIST": "artist",
        "ALBUM": "album",
        "DATE": "year",
        "GENRE": "genre",
        "TRACKNUMBER": "track",
        "DISCNUMBER": "disc",
        "COMPOSER": "composer",
        "PERFORMER": "performer",
        "DESCRIPTION": "description",
        "COMMENT": "comment",
    },
    "FLAC": {
        "TITLE": "title",
        "ARTIST": "artist",
        "ALBUM": "album",
        "DATE": "year",
        "GENRE": "genre",
        "TRACKNUMBER": "track",
        "DISCNUMBER": "disc",
        "COMPOSER": "composer",
        "PERFORMER": "performer",
        "COPYRIGHT": "copyright",
    },
    "ASF": {
        "Title": "title",
        "Author": "artist",
        "AlbumTitle": "album",
        "Description": "description",
        "Date": "year",
        "Genre": "genre",
        "TrackNumber": "track",
        "Composer": "composer",
        "WM/AlbumSubTitle": "album_subtitle",
    },
    "APE": {
        "Title": "title",
        "Artist": "artist",
        "Album": "album",
        "Date": "year",
        "Genre": "genre",
        "Tracknumber": "track",
        "Composer": "composer",
        "Publisher": "publisher",
    },
    "WAVE": {
        "TIT2": "title",
        "TPE1": "artist",
        "TALB": "album",
        "TYER": "year",
        "TCON": "genre",
        "TRCK": "track",
        "TCOM": "composer",
    },
}

# 统一键名 → 显示名（中文, English）。UI（面板）与 info() 共用，避免三处各写一份。
TAG_LABELS: dict[str, tuple[str, str]] = {
    "title": ("标题", "Title"),
    "artist": ("艺术家", "Artist"),
    "album": ("专辑", "Album"),
    "year": ("年份", "Year"),
    "genre": ("流派", "Genre"),
    "track": ("音轨", "Track"),
    "disc": ("碟片", "Disc"),
    "composer": ("作曲", "Composer"),
    "publisher": ("发行商", "Publisher"),
    "key": ("调性", "Key"),
    "encoder": ("编码设备", "Encoder"),
    "comment": ("备注", "Comment"),
    "grouping": ("组名", "Grouping"),
    "performer": ("表演者", "Performer"),
    "description": ("描述", "Description"),
    "copyright": ("版权", "Copyright"),
    "album_subtitle": ("专辑副标题", "Album Subtitle"),
    "format": ("格式", "Format"),
}


def tag_label(key: str) -> tuple[str, str]:
    """元数据键 → (中文, English)；未知键原样返回，方便发现新增的标签。"""
    return TAG_LABELS.get(key, (key, key))


# 各格式的 mime types
_MIME_TYPES: dict[str, str] = {
    "MP3": "audio/mpeg",
    "MPEG-4": "audio/mp4",
    "OGGVORBIS": "audio/ogg",
    "FLAC": "audio/flac",
    "ASF": "application/x-ms-wma",
    "WAVE": "audio/wav",
    "APE": "audio/x-ape",
}


def get_metadata(filepath: str | Path) -> dict[str, Any]:
    """打开音频文件并返回格式化的元数据。

    返回的字典包含:
        - format: 音频格式
        - bitrate: 比特率 (bps)
        - duration: 时长 (秒)
        - channels: 声道数
        - sample_rate: 采样率
        - title / artist / album / year / genre / track 等英文键（见 TAG_LABELS）
    """
    filepath = Path(filepath)
    try:
        audio = mutagen.File(filepath)
    except Exception as e:      # 容器头损坏 / 扩展名说谎 —— 元数据是装饰品，不能拖死加载
        logger.debug("metadata unreadable for %s: %s", filepath, e)
        return {}

    if audio is None:
        return {}

    # 判断格式
    raw = audio.__class__.__name__
    display_fmt = raw.rpartition("Decoder")[0] if "Decoder" in raw else raw
    tag_fmt = display_fmt  # key into _MAPS
    if audio.__class__.__name__.startswith("MP3"):
        display_fmt = tag_fmt = "MP3"
    elif audio.__class__.__name__.startswith("MP4"):
        tag_fmt = "MPEG-4"  # _MAPS key for MP4 container tags
        try:
            codec = audio.info.codec
            if codec and "alac" in str(codec).lower():
                display_fmt = "ALAC"
            elif codec and "aac" in str(codec).lower():
                display_fmt = "AAC"
            else:
                display_fmt = f"MP4 ({codec})" if codec else "MPEG-4"
        except Exception:
            display_fmt = "MPEG-4"
    elif audio.__class__.__name__ == "FLAC":
        display_fmt = tag_fmt = "FLAC"
    elif audio.__class__.__name__ == "OGGVORBIS":
        display_fmt = tag_fmt = "OGGVORBIS"
    elif audio.__class__.__name__ == "ASF":
        display_fmt = tag_fmt = "ASF"
    elif audio.__class__.__name__ == "WAVE":
        display_fmt = tag_fmt = "WAVE"
    elif audio.__class__.__name__.startswith("Monkeysaudio"):
        display_fmt = tag_fmt = "APE"

    result: dict[str, Any] = {
        "filename": filepath.name,
        "filepath": filepath,
        "format": display_fmt,
        "mime_type": _MIME_TYPES.get(display_fmt),
    }

    # 通用信息
    try:
        result["bitrate"] = audio.info.bitrate
    except Exception:
        pass
    try:
        result["duration"] = audio.info.length
    except Exception:
        pass

    # 解码相关
    try:
        info = audio.info
        if hasattr(info, "channels"):
            result["channels"] = info.channels
        if hasattr(info, "sample_rate"):
            result["sample_rate"] = info.sample_rate
    except Exception:
        pass

    # 元数据映射
    mapping = _MAPS.get(tag_fmt, {})
    if mapping and hasattr(audio, "tags"):
        for key, label in mapping.items():
            try:
                val = audio.tags.get(key)
                if val is not None:
                    # ASF/MP4 可能返回 list
                    if isinstance(val, list):
                        result[label] = ", ".join(str(v) for v in val)
                    else:
                        result[label] = str(val)
            except Exception:
                continue

    return result
