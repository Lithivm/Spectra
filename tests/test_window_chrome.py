"""无边框窗口的拖拽 / 缩放：热点判定必须基于客户区，而不是 frameGeometry。

真实事故：Windows 上无边框窗口仍有 DWM 的隐形边框，`frameGeometry()` 比客户区大几像素。
用 `frameGeometry().left() + 8` 当左边缘阈值，阈值落到了客户区**外面**，于是边缘热区
宽度实际为 0 —— 用户看到的是"整个窗口完全没法拖拽缩放"。这些测试钉住新口径。
"""

from __future__ import annotations

import sys

import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent

from spectra.frontend import window_chrome
from PyQt6.QtWidgets import QWidget

from spectra.frontend.window_chrome import (
    RESIZE_MARGIN, _TitleBarCard, edges_at, handle_frameless_press,
)


class _FakeWindowHandle:
    def __init__(self):
        self.calls: list[list[Qt.Edge]] = []

    def startSystemResize(self, edges):  # noqa: N802 (Qt 命名)
        self.calls.append(list(edges))
        return True


def _press(gx: float, gy: float, target) -> QMouseEvent:
    """在窗口内 widget 上构造一次"全局坐标 gx,gy"的按下事件。"""
    local = target.mapFromGlobal(QPoint(int(gx), int(gy)))
    return QMouseEvent(
        QEvent.Type.MouseButtonPress, QPointF(local), QPointF(gx, gy),
        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )


@pytest.fixture
def app():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def framed_window(app):
    """窗口 400×300 放在 (100, 200)，windowHandle 换成假对象。"""
    from spectra.frontend.main_window import MainWindow
    win = MainWindow()
    win.setMinimumSize(0, 0)   # 产品的最小窗口 1024×640，这里要小窗口方便算坐标
    win.resize(400, 300)
    win.move(100, 200)
    win.show()
    app.processEvents()
    fake = _FakeWindowHandle()
    win.windowHandle = lambda: fake  # type: ignore[method-assign]
    return win, fake


# ── 边缘判定 ────────────────────────────────────────────────────────────

def test_edges_at_detects_each_side(framed_window):
    win, _ = framed_window
    x, y, w, h = window_chrome.client_rect_global(win)
    assert edges_at(win, x + 2, y + h // 2) == [Qt.Edge.LeftEdge]
    assert edges_at(win, x + w - 3, y + h // 2) == [Qt.Edge.RightEdge]
    assert edges_at(win, x + w // 2, y + 2) == [Qt.Edge.TopEdge]
    assert edges_at(win, x + w // 2, y + h - 2) == [Qt.Edge.BottomEdge]


def test_edges_at_ignores_interior(framed_window):
    win, _ = framed_window
    x, y, w, h = window_chrome.client_rect_global(win)
    assert edges_at(win, x + w // 2, y + h // 2) == []


def test_edges_at_reaches_exactly_margin(framed_window):
    win, _ = framed_window
    x, y, _, h = window_chrome.client_rect_global(win)
    assert edges_at(win, x + RESIZE_MARGIN, y + h // 2) == [Qt.Edge.LeftEdge]
    assert edges_at(win, x + RESIZE_MARGIN + 1, y + h // 2) == []


def test_client_rect_uses_map_to_global_not_frame_geometry(framed_window):
    """frameGeometry 在真实平台会比客户区大；这里直接比对 mapToGlobal 口径。"""
    win, _ = framed_window
    origin = win.mapToGlobal(QPoint(0, 0))
    assert window_chrome.client_rect_global(win) == (
        origin.x(), origin.y(), win.width(), win.height())


def test_corner_reports_two_edges(framed_window):
    win, _ = framed_window
    x, y, _, _ = window_chrome.client_rect_global(win)
    got = edges_at(win, x + 1, y + 1)
    assert set(got) == {Qt.Edge.LeftEdge, Qt.Edge.TopEdge}


# ── 接管行为 ────────────────────────────────────────────────────────────

def test_press_on_edge_starts_system_resize(framed_window):
    win, fake = framed_window
    root = win.centralWidget()
    x, y, _, h = window_chrome.client_rect_global(win)
    assert handle_frameless_press(root, _press(x + 3, y + h // 2, root)) is True
    assert fake.calls == [[Qt.Edge.LeftEdge]]


def test_press_inside_does_not_resize(framed_window):
    win, fake = framed_window
    root = win.centralWidget()
    x, y, w, h = window_chrome.client_rect_global(win)
    assert handle_frameless_press(root, _press(x + w // 2, y + h // 2, root)) is False
    assert fake.calls == []


def test_maximized_window_ignores_edges(framed_window):
    win, fake = framed_window
    win.showMaximized()
    root = win.centralWidget()
    x, y, _, h = window_chrome.client_rect_global(win)
    assert handle_frameless_press(root, _press(x + 2, y + h // 2, root)) is False
    assert fake.calls == []


def test_right_button_does_not_resize(framed_window):
    win, fake = framed_window
    root = win.centralWidget()
    x, y, _, h = window_chrome.client_rect_global(win)
    ev = _press(x + 3, y + h // 2, root)
    ev = QMouseEvent(QEvent.Type.MouseButtonPress, ev.position(), ev.globalPosition(),
                     Qt.MouseButton.RightButton, Qt.MouseButton.RightButton,
                     Qt.KeyboardModifier.NoModifier)
    assert handle_frameless_press(root, ev) is False


def test_status_bar_bottom_edge_resizes(framed_window):
    """状态栏铺满底边：它必须也能发起缩放，否则底边永远是死的。"""
    win, fake = framed_window
    sb = win.statusBar()
    x, y, w, h = window_chrome.client_rect_global(win)
    event = _press(x + w // 2, y + h - 2, sb)
    handled = win.eventFilter(sb, event)
    assert handled is True
    assert fake.calls == [[Qt.Edge.BottomEdge]]


# ── 拖拽移动 ────────────────────────────────────────────────────────────

def test_root_gutter_drag_moves_window(framed_window):
    """边缘 8px 之外、卡片之内的留白也要能拖 —— 否则那是一块"死区"。"""
    win, _ = framed_window
    root = win.centralWidget()
    x, y, w, _ = window_chrome.client_rect_global(win)
    start = win.pos()
    press = _press(x + w // 2, y + RESIZE_MARGIN + 2, root)
    root.mousePressEvent(press)
    assert root._dragging is True

    move = QMouseEvent(
        QEvent.Type.MouseMove, QPointF(0, 0), QPointF(x + w // 2 + 30, y + RESIZE_MARGIN + 41),
        Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )
    root.mouseMoveEvent(move)
    assert win.pos() == start + QPoint(30, 39)
    root.mouseReleaseEvent(move)
    assert root._dragging is False


def test_titlebar_drag_is_delta_based(framed_window):
    """按住标题栏拖 10px，窗口就动 10px —— 与 frame/geometry 口径无关，不会跳。"""
    win, _ = framed_window
    card = next(c for c in win.centralWidget().findChildren(QWidget)
                if isinstance(c, _TitleBarCard))
    start = win.pos()
    x, y, w, _ = window_chrome.client_rect_global(win)
    card.mousePressEvent(_press(x + 40, y + 30, card))
    move = QMouseEvent(
        QEvent.Type.MouseMove, QPointF(0, 0), QPointF(x + 50, y + 40),
        Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )
    card.mouseMoveEvent(move)
    assert win.pos() == start + QPoint(10, 10)
