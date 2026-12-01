"""设计 token 的守门测试 —— 对比度下限 + 灰阶中性 + 档位单调。

为什么值得钉：这些是把「看起来对不对」量化的部分。改造前的 `TEXT_DIM` 只有
2.21:1（卡片上 1.80:1），却承载工具栏的功能标签（调色板 / 模式 / 刻度 / FFT）——
没有任何测试会报，只能靠人眼偶然发现。灰阶不中性（底偏冷、字偏暖）同理。

参考基准（NetHub design system）：ink 17.8:1、body 15.4、muted 8.8、muted-soft 5.2，
hairline 与卡面 1.36:1。
"""

from __future__ import annotations

import pytest

from spectra.frontend import styles


# ── WCAG 相对亮度 / 对比度 ─────────────────────────────────────────────

def _rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    assert len(h) == 6, f"不是 6 位 hex: {hex_color}"
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_color: str) -> float:
    r, g, b = _rgb(hex_color)
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(a: str, b: str) -> float:
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


GRAYS = (
    "BG_BASE", "BG_SURFACE", "BG_RAISED", "BG_WELL", "BORDER_SUB", "BORDER_MID",
    "TEXT_PRI", "TEXT_SEC", "TEXT_DIM", "AXIS_TEXT", "AXIS_TICK", "COLORBAR_BORDER",
    "PLAY_CURSOR", "WAVEFORM_LINE", "ACCENT",
)

# 只有语义色允许有色相（信号，不是装饰）
SEMANTIC = ("ACCENT_GRN", "ACCENT_AMB", "ACCENT_RED", "CUTOFF_LINE")


# ── 灰阶中性 ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", GRAYS)
def test_gray_tokens_are_neutral(name):
    """灰阶必须 R=G=B —— 冷暖混用会让画面发闷（历史问题：底偏冷、字偏暖）。"""
    r, g, b = _rgb(getattr(styles, name))
    assert r == g == b, f"{name} = {getattr(styles, name)} 不是中性灰"


def test_chrome_has_no_hue_at_all():
    """界面 chrome 是黑灰白同色系 —— 没有彩色强调色。

    `ACCENT` 是"更亮的灰"，不是品牌色；想给按钮/选中态上色之前，先过这一条。
    """
    for name in GRAYS + ("CURSOR_LINE",):
        r, g, b = _rgb(getattr(styles, name))
        assert r == g == b, f"{name} 带了色相 —— chrome 只用中性灰"


def test_semantic_colors_keep_their_hue():
    """语义色必须有色相：它们是"一眼可辨的状态信号"，去掉色相就失去意义。"""
    for name in SEMANTIC:
        r, g, b = _rgb(getattr(styles, name))
        assert max(r, g, b) - min(r, g, b) > 0.1, f"{name} 已经没有色相了"


def test_backgrounds_ladder():
    """卡片比画布亮（层次靠明度差，不靠阴影）；井槽比画布暗。"""
    assert luminance(styles.BG_SURFACE) > luminance(styles.BG_BASE) > luminance(styles.BG_WELL)
    assert luminance(styles.BG_RAISED) > luminance(styles.BG_SURFACE)


# ── 对比度下限 ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("token,floor", [
    ("TEXT_PRI", 12.0),      # 标题/正文
    ("TEXT_SEC", 6.5),       # 次级说明
    ("TEXT_DIM", 4.5),       # 功能标签 / 占位（AA 正文下限）
])
def test_text_contrast_on_surface(token, floor):
    got = contrast(getattr(styles, token), styles.BG_SURFACE)
    assert got >= floor, f"{token} on BG_SURFACE = {got:.2f} < {floor}"


def test_text_contrast_on_base():
    assert contrast(styles.TEXT_PRI, styles.BG_BASE) >= 12.0
    assert contrast(styles.TEXT_DIM, styles.BG_BASE) >= 5.0


@pytest.mark.parametrize("name", ["ACCENT_GRN", "ACCENT_AMB", "ACCENT_RED"])
def test_status_colors_readable_as_text(name):
    got = contrast(getattr(styles, name), styles.BG_SURFACE)
    assert got >= 4.5, f"{name} on BG_SURFACE = {got:.2f}（语义色当文字用，需过 AA）"


def test_highlight_reads_on_dark():
    assert contrast(styles.ACCENT, styles.BG_BASE) >= 5.0     # 高亮描边/文字
    assert contrast(styles.ACCENT, styles.BG_SURFACE) >= 4.5


def test_borders_are_visible():
    """描边必须看得见：1.04:1 那种等于没画（改造前的 BORDER_SUB）。"""
    assert contrast(styles.BORDER_SUB, styles.BG_SURFACE) >= 1.30
    assert contrast(styles.BORDER_MID, styles.BG_BASE) >= 1.80


# ── 档位 ───────────────────────────────────────────────────────────────

def test_font_sizes_are_a_monotonic_ladder():
    sizes = (styles.FS_XS, styles.FS_SM, styles.FS_BODY, styles.FS_MD, styles.FS_LG, styles.FS_XL)
    assert list(sizes) == sorted(sizes)
    assert len(set(sizes)) >= 4, "档位太碎和只有两档一样难用"
    assert styles.FS_XS >= 10, "最小字号低于 10px 在高 DPI 屏上读不清"


def test_spacing_is_a_4px_grid():
    steps = (styles.SPACE_1, styles.SPACE_2, styles.SPACE_3,
             styles.SPACE_4, styles.SPACE_5, styles.SPACE_6)
    assert steps == (4, 8, 12, 16, 24, 32)
    assert all(s % 4 == 0 for s in steps)


def test_corner_radii_ladder():
    assert styles.CORNER_SM < styles.CORNER_MD <= styles.CORNER_LG


def test_button_variants_exist():
    """三变体是组件层唯一的按钮样式来源；widget 里不该再自写 QSS。"""
    for variant in ("primary", "default", "ghost"):
        qss = styles.btn_qss(variant)
        assert "border-radius" in qss and "font-size" in qss
    assert styles.btn_qss("primary") != styles.btn_qss("default")


def test_font_stacks_name_a_cjk_fallback():
    """只写 Segoe UI 时，缺该字体的环境（CI / 无头渲染）中文会出豆腐块。"""
    assert any(f for f in styles.FONT_UI_STACK if "YaHei" in f or "Noto" in f)
    assert "monospace" in styles.FONT_MONO
