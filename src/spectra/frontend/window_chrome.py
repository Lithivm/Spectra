"""Frameless window chrome: root container, title-bar card, card/shadow helpers.

Kept apart from main_window.py: none of it depends on application state — pure
Qt geometry and styling, so it can be read and changed on its own.
"""

from __future__ import annotations

import itertools

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QGraphicsDropShadowEffect, QWidget

from spectra.frontend.styles import BG_BASE, BG_SURFACE, BORDER_SUB, CORNER_LG

_name_ids = itertools.count()


def unique_name(prefix: str) -> str:
    """唯一 objectName —— 卡片的 stylesheet 靠它限定作用域，不能撞。"""
    return f"_{prefix}_{next(_name_ids)}"


def _shadow(radius: int = 24, opacity: int = 70) -> QGraphicsDropShadowEffect:
    fx = QGraphicsDropShadowEffect()
    fx.setBlurRadius(radius)
    fx.setOffset(0, 6)
    c = QColor("#000000")
    c.setAlpha(opacity)
    fx.setColor(c)
    return fx


def _card(radius: int = CORNER_LG) -> QWidget:
    name = unique_name("card")
    w = QWidget()
    w.setObjectName(name)
    w.setStyleSheet(f"""
        #{name} {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUB};
            border-radius: {radius}px;
        }}
    """)
    return w


class _RootWidget(QWidget):
    """Root container — provides native edge-resize for the frameless window."""

    _MARGIN = 8  # px from window edge that triggers resize

    def paintEvent(self, event) -> None:
        # Explicitly fill BG_BASE. A bare QWidget whose stylesheet sets only
        # `background:` (no border) is NOT auto-filled by Qt — the buffer stays
        # black. Cards render because their stylesheet carries a border.
        super().paintEvent(event)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BG_BASE))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            win = self.window()
            geo = win.frameGeometry()
            gx, gy = event.globalPosition().x(), event.globalPosition().y()
            m = self._MARGIN
            edges = []
            if gx <= geo.left() + m:
                edges.append(Qt.Edge.LeftEdge)
            if gx >= geo.right() - m:
                edges.append(Qt.Edge.RightEdge)
            if gy <= geo.top() + m:
                edges.append(Qt.Edge.TopEdge)
            if gy >= geo.bottom() - m:
                edges.append(Qt.Edge.BottomEdge)
            if edges:
                wh = win.windowHandle()
                if wh is not None:
                    wh.startSystemResize(edges)
                    return
        super().mousePressEvent(event)


class _TitleBarCard(QWidget):
    """Toolbar card that doubles as the frameless window's title bar.

    Drag on any non-interactive area to move (empty space, labels and separators
    are mouse-transparent so events fall through here); double-click to
    maximize/restore. Interactive children (buttons, combos) keep their own events.
    """

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            win = self.window()
            self._drag_offset = event.globalPosition().toPoint() - win.frameGeometry().topLeft()
            self._dragging = True

    def mouseMoveEvent(self, event) -> None:
        if getattr(self, "_dragging", False):
            self.window().move(event.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False

    def mouseDoubleClickEvent(self, event) -> None:
        win = self.window()
        if win.isMaximized():
            win.showNormal()
        else:
            win.showMaximized()
