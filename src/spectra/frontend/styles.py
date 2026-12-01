"""Spectra design tokens — single source of truth for colors, fonts, geometry, QSS.

规则（改这里之前先读 docs/architecture/frontend.md 的「设计系统」一节）：

1. **灰阶必须中性（R=G=B）**。冷暖混用会让画面发闷 —— 历史问题：底色偏冷、文字偏暖。
2. **没有强调色**：界面是黑灰白同色系，主次只靠明度与字重。`ACCENT` 是"更亮的灰"，
   用在 hover 描边 / 选中 / 进度填充。唯一的彩色是语义色（成功/警告/错误）——
   它们是"信号"，不是装饰。
3. **层级靠字重，不靠字号**。正文 11 / 次级 11 / 标题 13，靠 400/600/700 拉开。
4. **间距走 4px 网格**：`SPACE_1..SPACE_6` = 4/8/12/16/24/32。布局里不写裸数字。
5. **数字与地址用等宽**（`FONT_MONO`），数值右对齐、定宽 —— 位数变了不跳。
6. 所有 token 对的对比度下限由 `tests/test_contrast.py` 钉住（灰阶中性性也一起钉）。
"""

# ── Backgrounds（中性灰，R=G=B）───────────────────────────────────────────────
BG_BASE = "#252525"      # window root / canvas around cards
BG_SURFACE = "#2F2F2F"   # cards / panels (brighter than base = 层级)
BG_RAISED = "#3A3A3A"    # hover on surface rows, menu highlight
BG_WELL = "#1B1B1B"      # sunken wells: progress tracks, code areas, icon buttons
BG_CANVAS = "#000000"    # spectrogram canvas == LUT flat floor (must stay in sync)
CARD_INSET = 4           # inset well between card border and content

# ── Borders ───────────────────────────────────────────────────────────────────
BORDER_SUB = "#444444"   # card outlines（≈1.37:1 on surface，看得见）
BORDER_MID = "#525252"   # inputs / dividers / 控件描边

# ── Highlight（无强调色：只靠"更亮的灰"）────────────────────────────────────
# 这套界面没有彩色强调：主次只靠明度与字重区分。历史上 ACCENT 曾是暖白/金色，
# 但只有中性灰的内部才有"安静的工具感"——想加色块之前先问一句是不是真有必要。
ACCENT = "#E8E8E8"           # 高亮：hover 描边 / 进度填充（"更亮的灰"，不是品牌色）

# ── Status（语义色，保留色相）────────────────────────────────────────────────
ACCENT_GRN = "#4ADE80"   # success / ok
ACCENT_AMB = "#F5B942"   # warning
ACCENT_RED = "#F47A72"   # error / clipping

# ── Text（中性灰阶，三级文字都过 AA 4.5:1）──────────────────────────────────
TEXT_PRI = "#F5F5F5"     # 标题 / 正文
TEXT_SEC = "#B8B8B8"     # 次级说明（on surface 6.75:1）
TEXT_DIM = "#A0A0A0"     # 三级：功能标签 / 占位（on surface 5.12:1）

# ── Axis & markers ────────────────────────────────────────────────────────────
AXIS_TEXT = "#A8A8A8"       # axis tick labels
AXIS_TICK = "#8E8E8E"       # tick marks
AXIS_GRID = "rgba(120, 120, 120, 40)"  # grid lines
COLORBAR_BORDER = "#6A6A6A"

CURSOR_LINE = "#FFFFFF"     # hover cursor line (alpha applied at use site)
PLAY_CURSOR = "#F0F0F0"     # playback position line（刻意不用强调色：在彩色谱上要中性才看得清）
CUTOFF_LINE = ACCENT_RED    # high-freq cutoff annotation
WAVEFORM_LINE = "#E8E8E8"   # waveform envelope (alpha applied at use site)

# ── Overlays & progress ───────────────────────────────────────────────────────
OVERLAY_BG = "rgba(0, 0, 0, 150)"    # loading overlay scrim
PROGRESS_FILL = ACCENT               # progress chunk / floating bar fill
PROGRESS_BG = BG_WELL                # progress track

# ── Font ───────────────────────────────────────────────────────────────────────
# 显式给 CJK 回退：只写 "Segoe UI" 时，缺 Segoe UI 的环境（CI/无头渲染）会出豆腐块。
FONT_UI_STACK = ("Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei")
FONT_MONO_STACK = ("Cascadia Mono", "Consolas", "Courier New")
# QSS 用整段字体栈（已经是带引号的列表，直接插进 f-string，别再加引号）
FONT_UI = ", ".join(f'"{f}"' for f in FONT_UI_STACK) + ", sans-serif"
FONT_MONO = ", ".join(f'"{f}"' for f in FONT_MONO_STACK) + ", monospace"
FONT_FAMILY = FONT_UI

FS_XS = 10   # axis ticks / section labels / captions
FS_SM = 11   # status bar / hints
FS_BODY = 11 # rows / toolbar labels
FS_MD = 12   # dialog body
FS_LG = 13   # panel titles / card titles
FS_XL = 15   # brand

# ── Spacing（4px 网格）────────────────────────────────────────────────────────
SPACE_1 = 4
SPACE_2 = 8
SPACE_3 = 12
SPACE_4 = 16
SPACE_5 = 24
SPACE_6 = 32

# ── Geometry ───────────────────────────────────────────────────────────────────
CORNER_SM = 8    # buttons / combos / inputs / rows
CORNER_MD = 10   # floating chips / progress labels
CORNER_LG = 12   # cards / dialogs
SIDE = 36        # Y-axis width == colorbar width (single alignment constant)
BTN_H = 32       # unified toolbar control height
# 窗口最小尺寸：再小工具栏会挤成一团、右面板会截字
# 最小窗口：**实测值**，不是拍脑袋。工具栏在紧凑模式下（隐藏字段名标签/分隔线、
# 下拉收窄）布局最小宽度 = 1108px，取整到 1112。声明得比这更小时 Qt 也做不到，
# 表现就是"窗口在窄屏上根本缩不下去"（tests/test_window_chrome.py 钉着这条）。
MIN_WINDOW_W = 1112
MIN_WINDOW_H = 600


# ══════════════════════════════════════════════════════════════════════════════
# QSS 工厂 —— 组件样式只在这里定义，widget 里不再各写一套
# ══════════════════════════════════════════════════════════════════════════════

def btn_qss(variant: str = "default", height: int = BTN_H) -> str:
    """按钮三变体：primary（主路径）/ default（次要）/ ghost（低权重）。

    primary 描边亮一档 + 字重 600（没有色块）；default 是常规描边块；
    ghost 只留一条 hairline 描边、没有底色，hover 才出底。
    禁用态统一用前景降级（Qt 没有 opacity），别用 `color: gray` 这种随手值。
    """
    base = (
        f"QPushButton, QToolButton {{"
        f" min-height: {height}px; padding: 0 {SPACE_3}px;"
        f" border-radius: {CORNER_SM}px; font-size: {FS_BODY}px;"
    )
    if variant == "primary":
        # 没有色块：描边比 default 亮一档 + 字重 600，靠这两点表达"主路径"
        return (
            base
            + f" border: 1px solid {TEXT_DIM}; color: {TEXT_PRI};"
            f" background: {BG_BASE}; font-weight: 600; }}"
            f" QPushButton:hover, QToolButton:hover {{"
            f" border-color: {ACCENT}; background: {BG_RAISED}; }}"
            f" QPushButton:pressed, QToolButton:pressed {{ background: {BG_WELL}; }}"
            f" QPushButton:disabled, QToolButton:disabled {{"
            f" border-color: {BORDER_SUB}; color: {TEXT_DIM}; }}"
        )
    if variant == "ghost":
        return (
            base
            + f" border: 1px solid {BORDER_SUB}; color: {TEXT_SEC};"
            f" background: transparent; }}"
            f" QPushButton:hover, QToolButton:hover {{"
            f" border-color: {BORDER_MID}; background: {BG_RAISED}; color: {TEXT_PRI}; }}"
            f" QPushButton:pressed, QToolButton:pressed {{ background: {BG_WELL}; }}"
            f" QPushButton:disabled, QToolButton:disabled {{"
            f" border-color: {BORDER_SUB}; color: {TEXT_DIM}; }}"
        )
    return (
        base
        + f" border: 1px solid {BORDER_MID}; color: {TEXT_PRI}; background: {BG_BASE}; }}"
        f" QPushButton:hover, QToolButton:hover {{"
        f" border-color: {ACCENT}; color: {TEXT_PRI}; }}"
        f" QPushButton:pressed, QToolButton:pressed {{ background: {BG_RAISED}; }}"
        f" QPushButton:disabled, QToolButton:disabled {{"
        f" border-color: {BORDER_SUB}; color: {TEXT_DIM}; }}"
    )


def window_btn_qss(danger: bool = False) -> str:
    """无边框窗口控制（— □ ×）：ghost 变体，关闭键 hover 变红。"""
    hover = (
        f" background: {ACCENT_RED}; color: #FFFFFF; border-radius: {CORNER_SM}px; }}"
        if danger else
        f" background: {BG_RAISED}; color: {TEXT_PRI}; border-radius: {CORNER_SM}px; }}"
    )
    return (
        f"QPushButton {{ color: {TEXT_SEC}; background: transparent; border: none;"
        f" border-radius: {CORNER_SM}px; }}"
        f"QPushButton:hover {{{hover}"
        f"QPushButton:pressed {{ background: {BG_WELL}; }}"
    )


def output_btn_qss() -> str:
    """输出通道按钮：定宽、左侧对齐、hover 有底色（只改描边太弱）。"""
    return (
        f"QToolButton {{ color: {TEXT_PRI}; background: {BG_BASE};"
        f" border: 1px solid {BORDER_MID}; border-radius: {CORNER_SM}px;"
        f" padding: 0 {SPACE_2}px; font-size: {FS_MD}px; text-align: left; }}"
        f" QToolButton:hover {{ background: {BG_RAISED}; border-color: {ACCENT}; }}"
        f" QToolButton:pressed {{ background: {BG_SURFACE}; border-color: {ACCENT}; }}"
    )


def menu_qss() -> str:
    """QMenu 不在全局样式表里，得自带（分组表头是 disabled item）。"""
    return (
        f"QMenu {{ background: {BG_SURFACE}; border: 1px solid {BORDER_MID};"
        f" border-radius: {CORNER_SM}px; padding: {SPACE_1}px; font-size: {FS_MD}px; }}"
        f" QMenu::item {{ color: {TEXT_PRI}; background: transparent;"
        f" padding: 6px 18px 6px 10px; border-radius: {CORNER_SM}px; }}"
        f" QMenu::item:selected {{ background: {BG_RAISED}; color: {TEXT_PRI}; }}"
        f" QMenu::item:disabled {{ color: {TEXT_DIM}; font-weight: 600; }}"
    )


def combo_qss() -> str:
    """下拉框：与按钮同高同圆角；focus 出强调色描边（Qt 无 :focus-visible）。"""
    return (
        f"QComboBox {{ background: {BG_BASE}; border: 1px solid {BORDER_MID};"
        f" border-radius: {CORNER_SM}px; color: {TEXT_PRI};"
        f" padding: 0 {SPACE_2}px; font-size: {FS_BODY}px; }}"
        f" QComboBox:hover {{ border-color: {TEXT_DIM}; }}"
        f" QComboBox:focus {{ border-color: {ACCENT}; }}"
        f" QComboBox:disabled {{ color: {TEXT_DIM}; border-color: {BORDER_SUB}; }}"
        f" QComboBox::drop-down {{ border: none; width: 18px; }}"
        f" QComboBox QAbstractItemView {{ background: {BG_RAISED};"
        f" border: 1px solid {BORDER_MID}; border-radius: {CORNER_SM}px;"
        f" selection-background-color: {BG_RAISED}; selection-color: {TEXT_PRI};"
        f" color: {TEXT_PRI}; padding: {SPACE_1}px; outline: none; }}"
    )


def label_qss(color: str = TEXT_DIM, size: int = FS_SM, weight: int = 400) -> str:
    """工具栏里那些"控件名"标签（调色板/模式/刻度）—— 它们是功能标签，不是装饰。"""
    return (
        f"color: {color}; font-size: {size}px; font-weight: {weight};"
        f" background: transparent; border: none;"
    )
