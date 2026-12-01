"""Frameless window chrome: root container, title-bar card, card/shadow helpers.

Kept apart from main_window.py: none of it depends on application state — pure
Qt geometry and styling, so it can be read and changed on its own.
"""

from __future__ import annotations

import itertools

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QGraphicsDropShadowEffect, QWidget

from spectra.frontend.styles import BG_BASE, BG_SURFACE, BORDER_SUB, CORNER_LG

_name_ids = itertools.count()

RESIZE_MARGIN = 8  # px from the client edge that triggers a native resize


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


def client_rect_global(win) -> tuple[int, int, int, int]:
    """客户区在屏幕上的 (x, y, w, h)。

    必须用 `mapToGlobal(0,0)` + `size()`，不能用 `frameGeometry()`：无边框窗口在
    Windows 上仍有 DWM 的隐形边框（frameGeometry 比客户区大几像素），拿它算边缘热区
    会让热区整体偏到客户区外面 —— 表现就是"窗口完全没法拖拽缩放"。
    """
    top_left = win.mapToGlobal(QPoint(0, 0))
    return top_left.x(), top_left.y(), win.width(), win.height()


def edges_at(win, gx: int, gy: int, margin: int = RESIZE_MARGIN) -> list[Qt.Edge]:
    """全局坐标 (gx, gy) 落在窗口哪几条边上（空列表 = 不在边缘）。"""
    x, y, w, h = client_rect_global(win)
    edges: list[Qt.Edge] = []
    if gx <= x + margin:
        edges.append(Qt.Edge.LeftEdge)
    if gx >= x + w - margin:
        edges.append(Qt.Edge.RightEdge)
    if gy <= y + margin:
        edges.append(Qt.Edge.TopEdge)
    if gy >= y + h - margin:
        edges.append(Qt.Edge.BottomEdge)
    return edges


def handle_frameless_press(widget, event) -> bool:
    """边缘按下 → 交给系统做原生缩放。返回 True 表示已接管这次按下。

    任何铺到窗口边缘的控件（根容器、状态栏）都该走这里，否则那条边就缩不动。
    """
    if event.button() != Qt.MouseButton.LeftButton:
        return False
    win = widget.window()
    if win.isMaximized() or win.isFullScreen():
        return False
    gx, gy = int(event.globalPosition().x()), int(event.globalPosition().y())
    edges = edges_at(win, gx, gy)
    if not edges:
        return False
    wh = win.windowHandle()
    if wh is None:
        return False
    wh.startSystemResize(edges)
    return True


class _MoveDrag:
    """按住任意空白处拖窗口 —— 用"起点差量"，避免 frame/geometry 口径不一致导致跳。"""

    def _begin_move(self, event) -> None:
        self._drag_from = event.globalPosition().toPoint()
        self._drag_win_pos = self.window().pos()
        self._dragging = True

    def _continue_move(self, event) -> None:
        if not getattr(self, "_dragging", False):
            return
        delta = event.globalPosition().toPoint() - self._drag_from
        self.window().move(self._drag_win_pos + delta)

    def _end_move(self, event) -> None:
        self._dragging = False


class _RootWidget(QWidget, _MoveDrag):
    """Root container — native edge-resize + drag from the outer gutter."""

    def paintEvent(self, event) -> None:
        # Explicitly fill BG_BASE. A bare QWidget whose stylesheet sets only
        # `background:` (no border) is NOT auto-filled by Qt — the buffer stays
        # black. Cards render because their stylesheet carries a border.
        super().paintEvent(event)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BG_BASE))

    def mousePressEvent(self, event) -> None:
        if handle_frameless_press(self, event):
            return
        if event.button() == Qt.MouseButton.LeftButton:
            # 四周留白也当标题栏用：否则边缘 8px 之外那几像素是个"死区"，
            # 按下去既不拖也不缩，看着像窗口抽风。
            self._begin_move(event)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        self._continue_move(event)

    def mouseReleaseEvent(self, event) -> None:
        self._end_move(event)


class _TitleBarCard(QWidget, _MoveDrag):
    """Toolbar card that doubles as the frameless window's title bar.

    Drag on any non-interactive area to move (empty space, labels and separators
    are mouse-transparent so events fall through here); double-click to
    maximize/restore. Interactive children (buttons, combos) keep their own events.
    """

    def mousePressEvent(self, event) -> None:
        if handle_frameless_press(self, event):
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._begin_move(event)

    def mouseMoveEvent(self, event) -> None:
        self._continue_move(event)

    def mouseReleaseEvent(self, event) -> None:
        self._end_move(event)

    def mouseDoubleClickEvent(self, event) -> None:
        win = self.window()
        if win.isMaximized():
            win.showNormal()
        else:
            win.showMaximized()
