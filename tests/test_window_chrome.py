"""无边框窗口的拖拽 / 缩放 / 光标 / 紧凑模式。

真实事故链（用户报"拖不动、缩不了、光标不变形"）：
1. `FramelessWindowHint` 在 Windows 上落地成 `WS_POPUP`，没有 `WS_THICKFRAME` →
   系统不画尺寸光标，也不接 `SC_SIZE`，`startSystemResize()` 调用成功但什么都不发生。
   → 改成自绘：自己判边缘、自己设光标、自己 setGeometry。
2. 工具栏的装饰标签 + 分隔线让布局最小宽度涨到 1478px，而 `setMinimumSize` 声称 1024 ——
   窗口在窄屏上根本没机会缩到那个尺寸，边缘还可能落到屏幕外。
   → 标签不再贡献最小宽度 + 窄窗口下进紧凑模式，并把最小宽度改成实测值。
"""

from __future__ import annotations

import sys

import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication, QWidget

from spectra.frontend import window_chrome
from spectra.frontend.window_chrome import (
    RESIZE_MARGIN, FramelessInteractor, client_rect_global, cursor_for, edges_at,
)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def mw(app):
    """1200×600 放在 (100,200)：小于紧凑阈值，且留出缩放余量。"""
    from spectra.frontend.main_window import MainWindow
    win = MainWindow()
    # 别把最小尺寸清成 0：清掉后 Qt 会退回按 minimumSizeHint（~1476）钳制，
    # resize(1200) 根本到不了，紧凑模式也就测不出来。产品的最小尺寸就是能用到的下限。
    _card(win).apply_compact(True)   # 先收窄，否则会被常规模式的布局地板挡住
    win.resize(1200, 700)            # 高度留出余量：MIN_WINDOW_H 会钳住缩放用例
    win.move(100, 200)
    win.show()
    app.processEvents()
    return win


def _card(win):
    return next(c for c in win.centralWidget().findChildren(QWidget)
                if type(c).__name__ == "_TitleBarCard")


def _ev(kind, gx, gy, target, button=Qt.MouseButton.LeftButton,
        buttons=Qt.MouseButton.NoButton) -> QMouseEvent:
    local = target.mapFromGlobal(QPoint(int(gx), int(gy)))
    return QMouseEvent(kind, QPointF(local), QPointF(gx, gy), button, buttons,
                       Qt.KeyboardModifier.NoModifier)


def _press(target, gx, gy, button=Qt.MouseButton.LeftButton):
    return _ev(QEvent.Type.MouseButtonPress, gx, gy, target, button, button)


def _move(target, gx, gy):
    return _ev(QEvent.Type.MouseMove, gx, gy, target, Qt.MouseButton.NoButton,
               Qt.MouseButton.LeftButton)


# ── 边缘几何 ────────────────────────────────────────────────────────────

def test_edges_at_detects_each_side(mw):
    x, y, w, h = client_rect_global(mw)
    assert edges_at(mw, x + 2, y + h // 2) == [Qt.Edge.LeftEdge]
    assert edges_at(mw, x + w - 3, y + h // 2) == [Qt.Edge.RightEdge]
    assert edges_at(mw, x + w // 2, y + 2) == [Qt.Edge.TopEdge]
    assert edges_at(mw, x + w // 2, y + h - 2) == [Qt.Edge.BottomEdge]


def test_edges_at_ignores_interior_and_respects_margin(mw):
    x, y, w, h = client_rect_global(mw)
    assert edges_at(mw, x + w // 2, y + h // 2) == []
    assert edges_at(mw, x + RESIZE_MARGIN, y + h // 2) == [Qt.Edge.LeftEdge]
    assert edges_at(mw, x + RESIZE_MARGIN + 1, y + h // 2) == []


def test_corner_reports_two_edges(mw):
    x, y, _, _ = client_rect_global(mw)
    assert set(edges_at(mw, x + 1, y + 1)) == {Qt.Edge.LeftEdge, Qt.Edge.TopEdge}


def test_client_rect_uses_map_to_global(mw):
    origin = mw.mapToGlobal(QPoint(0, 0))
    assert client_rect_global(mw) == (origin.x(), origin.y(), mw.width(), mw.height())


@pytest.mark.parametrize("edges,shape", [
    ([Qt.Edge.LeftEdge], Qt.CursorShape.SizeHorCursor),
    ([Qt.Edge.RightEdge], Qt.CursorShape.SizeHorCursor),
    ([Qt.Edge.TopEdge], Qt.CursorShape.SizeVerCursor),
    ([Qt.Edge.BottomEdge], Qt.CursorShape.SizeVerCursor),
    ([Qt.Edge.LeftEdge, Qt.Edge.TopEdge], Qt.CursorShape.SizeFDiagCursor),
    ([Qt.Edge.RightEdge, Qt.Edge.BottomEdge], Qt.CursorShape.SizeFDiagCursor),
    ([Qt.Edge.RightEdge, Qt.Edge.TopEdge], Qt.CursorShape.SizeBDiagCursor),
    ([Qt.Edge.LeftEdge, Qt.Edge.BottomEdge], Qt.CursorShape.SizeBDiagCursor),
    ([], Qt.CursorShape.ArrowCursor),
])
def test_cursor_mapping(edges, shape):
    assert cursor_for(edges) == shape


# ── 缩放 ────────────────────────────────────────────────────────────────

def test_drag_right_edge_widens_window(mw):
    it = FramelessInteractor(mw)
    x, y, w, h = client_rect_global(mw)
    assert it.press(_press(mw, x + w - 3, y + h // 2)) is True
    it.move(_move(mw, x + w - 3 + 60, y + h // 2))
    assert mw.width() == w + 60
    it.release()
    assert it.busy is False


def test_drag_left_edge_keeps_right_border_fixed(mw):
    it = FramelessInteractor(mw)
    x, y, w, h = client_rect_global(mw)
    right_before = x + w
    it.press(_press(mw, x + 3, y + h // 2))
    it.move(_move(mw, x + 3 + 40, y + h // 2))
    x2, _, w2, _ = client_rect_global(mw)
    assert w2 == w - 40
    assert x2 + w2 == right_before     # 对边不动


def test_drag_bottom_edge_changes_height(mw):
    it = FramelessInteractor(mw)
    x, y, w, h = client_rect_global(mw)
    it.press(_press(mw, x + w // 2, y + h - 3))
    it.move(_move(mw, x + w // 2, y + h - 3 - 80))
    assert mw.height() == h - 80


def test_resize_clamps_at_minimum_but_keeps_anchor(mw):
    """被最小尺寸钳住时，拖左边缘不能让右边界跟着跑。"""
    floor = mw.width() - 100          # 比当前窄 100，拖 400 就会撞到下限
    mw.setMinimumSize(floor, mw.height() - 100)
    it = FramelessInteractor(mw)
    x, y, w, h = client_rect_global(mw)
    right_before = x + w
    it.press(_press(mw, x + 3, y + h // 2))
    it.move(_move(mw, x + 400, y + h // 2))     # 远超最小宽度
    x2, _, w2, _ = client_rect_global(mw)
    assert w2 == mw.minimumWidth()
    assert x2 + w2 == right_before


def test_right_button_does_not_start_resize(mw):
    it = FramelessInteractor(mw)
    x, y, w, h = client_rect_global(mw)
    ev = _press(mw, x + w - 3, y + h // 2, button=Qt.MouseButton.RightButton)
    assert it.press(ev) is False
    assert it.busy is False


def test_maximized_window_has_no_resize_edges(mw):
    mw.showMaximized()
    it = FramelessInteractor(mw)
    x, y, _, h = client_rect_global(mw)
    assert it.hit_test(x + 2, y + h // 2) == []


# ── 光标 ────────────────────────────────────────────────────────────────

def test_cursor_turns_into_resize_shape_on_edge(mw):
    it = FramelessInteractor(mw)
    x, y, w, h = client_rect_global(mw)
    it.move(_move(mw, x + w // 2, y + h // 2))
    assert mw.cursor().shape() == Qt.CursorShape.ArrowCursor
    it.move(_move(mw, x + 2, y + h // 2))
    assert mw.cursor().shape() == Qt.CursorShape.SizeHorCursor
    it.move(_move(mw, x + w // 2, y + 2))
    assert mw.cursor().shape() == Qt.CursorShape.SizeVerCursor


# ── 拖拽移动 ────────────────────────────────────────────────────────────

def test_gutter_drag_moves_window(mw):
    """四周留白（根容器）也要能拖 —— 否则边缘 8px 之外是死区。"""
    root = mw.centralWidget()
    x, y, w, _ = client_rect_global(mw)
    start = mw.pos()
    root.mousePressEvent(_press(root, x + w // 2, y + RESIZE_MARGIN + 2))
    root.mouseMoveEvent(_move(root, x + w // 2 + 30, y + RESIZE_MARGIN + 41))
    assert mw.pos() == start + QPoint(30, 39)


def test_titlebar_drag_is_delta_based(mw):
    card = _card(mw)
    x, y, _, _ = client_rect_global(mw)
    start = mw.pos()
    card.mousePressEvent(_press(card, x + 40, y + 30))
    card.mouseMoveEvent(_move(card, x + 55, y + 50))
    assert mw.pos() == start + QPoint(15, 20)


def test_dragging_maximized_restores_window(mw):
    """最大化状态按住标题栏拖 = 还原（Windows 行为），第一次 move 就还原。"""
    mw.showMaximized()
    root = mw.centralWidget()
    x, y, w, _ = client_rect_global(mw)
    root.mousePressEvent(_press(root, x + w // 2, y + 20))
    root.mouseMoveEvent(_move(root, x + w // 2 + 20, y + 30))
    assert not mw.isMaximized()


# ── 状态栏（铺满窗口底边）───────────────────────────────────────────────

def test_status_bar_bottom_edge_resizes(mw):
    sb = mw.statusBar()
    x, y, w, h = client_rect_global(mw)
    before = mw.height()
    sb.mousePressEvent(_press(sb, x + w // 2, y + h - 2))
    sb.mouseMoveEvent(_move(sb, x + w // 2, y + h - 2 - 50))
    assert mw.height() == before - 50


def test_status_bar_interior_press_does_not_resize(mw):
    """状态栏中间按下不缩放（当成普通按下），别抢走底边以外的点击。"""
    sb = mw.statusBar()
    x, y, w, h = client_rect_global(mw)
    before = mw.size()
    sb.mousePressEvent(_press(sb, x + w // 2, y + h - 20))
    sb.mouseMoveEvent(_move(sb, x + w // 2 + 40, y + h - 60))
    assert mw.size() == before



# ── 紧凑模式 / 最小窗口 ────────────────────────────────────────────────

def test_compact_mode_hides_decorations_and_narrows_combos(mw):
    card = _card(mw)
    card.apply_compact(True)
    assert all(not w.isVisible() or not card.isVisible() for w in card._compact_hide)
    assert card._compact_combos
    assert card.layout().spacing() == window_chrome.SPACE_2
    card.apply_compact(False)
    assert card.layout().spacing() == window_chrome.SPACE_3


def test_compact_mode_is_idempotent(mw):
    card = _card(mw)
    card.apply_compact(True)
    combo, normal_w = card._compact_combos[0]
    combo.setFixedWidth(999)          # 人为破坏，若再次 apply 不生效就说明短路了
    card.apply_compact(True)
    assert combo.width() == 999


def test_declared_minimum_is_reachable_and_toolbar_fits(mw):
    """最小窗口必须真能缩到，且缩到时工具栏内容放得下（不溢出、不重叠）。

    注意：布局的 minimumSizeHint（~1332）**不**是障碍 —— 显式 setMinimumSize 覆盖它。
    之前把 1024 写进 token 却没验证，结果窗口在窄屏上根本缩不下去。
    """
    from spectra.frontend.styles import MIN_WINDOW_H, MIN_WINDOW_W

    card = _card(mw)
    mw.resize(MIN_WINDOW_W, MIN_WINDOW_H)
    QApplication.processEvents()
    assert mw.width() == MIN_WINDOW_W
    assert card._compact is True, "最小宽度下应该已经在紧凑模式"
    assert card.minimumSizeHint().width() <= card.width(), "工具栏内容放不下"


def test_labels_come_back_when_window_widens(mw):
    """回归：缩窄再拉宽，字段名标签必须回到屏幕上（曾因阈值/可见性处理漏掉）。"""
    card = _card(mw)
    mw.resize(1440, 700)
    QApplication.processEvents()
    assert card._compact is False
    assert any(w.isVisible() for w in card._compact_hide)
    mw.resize(1200, 700)
    QApplication.processEvents()
    assert card._compact is True
    mw.resize(1440, 700)
    QApplication.processEvents()
    assert card._compact is False
    assert any(w.isVisible() for w in card._compact_hide)
