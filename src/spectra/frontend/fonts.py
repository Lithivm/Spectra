"""QFont 构造 —— QSS 用字体栈字符串，QPainter 里需要 QFont 对象。

单独一个模块的理由：`styles.py` 保持纯数据（零 Qt），而绘制代码（轴、波形、滑块、
标签）需要把字体栈装进 QFont。Qt6 的 `QFont.setFamilies()` 才是真正的回退列表；
`QFont("Segoe UI, Microsoft YaHei")` 会把整串当一个家族名，匹配不上。
"""

from __future__ import annotations

from PyQt6.QtGui import QFont

from spectra.frontend.styles import FONT_MONO_STACK, FONT_UI_STACK


def ui_font(size_px: int, weight: int = 400) -> QFont:
    font = QFont(FONT_UI_STACK[0])
    font.setFamilies(list(FONT_UI_STACK))
    font.setPixelSize(size_px)
    font.setWeight(QFont.Weight(weight))
    return font


def mono_font(size_px: int, weight: int = 400) -> QFont:
    font = QFont(FONT_MONO_STACK[0])
    font.setFamilies(list(FONT_MONO_STACK))
    font.setPixelSize(size_px)
    font.setWeight(QFont.Weight(weight))
    return font
