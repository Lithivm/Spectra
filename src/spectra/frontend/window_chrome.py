"""Frameless window chrome: root container, title-bar card, drag/resize interactor.

Kept apart from main_window.py: none of it depends on application state — pure
Qt geometry and styling, so it can be read and changed on its own.

**为什么不用 startSystemResize / 系统边缘探测**：`FramelessWindowHint` 在 Windows 上
落地成 `WS_POPUP`，没有 `WS_THICKFRAME`。结果系统既不画尺寸光标，也不接 `SC_SIZE` ——
`startSystemResize()` 调用成功但什么都不会发生，边缘按下等于空操作。
所以这里自己判定边缘、自己设光标、自己 setGeometry。
"""

from __future__ import annotations

import itertools

from PyQt6.QtCore import QPoint, QSize, Qt
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QGraphicsDropShadowEffect, QStatusBar, QWidget

from spectra.frontend.styles import (
    BG_BASE, BG_SURFACE, BORDER_SUB, CORNER_LG, SPACE_2, SPACE_3,
)

_name_ids = itertools.count()

RESIZE_MARGIN = 8      # 距客户区边缘多少 px 内算缩放带
MIN_DRAG_SIZE = 200    # 自绘缩放时的兜底下限（窗口自身 minimumSize 通常更大）

_EDGE_CURSORS = {
    frozenset({Qt.Edge.LeftEdge, Qt.Edge.TopEdge}): Qt.CursorShape.SizeFDiagCursor,
    frozenset({Qt.Edge.RightEdge, Qt.Edge.BottomEdge}): Qt.CursorShape.SizeFDiagCursor,
    frozenset({Qt.Edge.RightEdge, Qt.Edge.TopEdge}): Qt.CursorShape.SizeBDiagCursor,
    frozenset({Qt.Edge.LeftEdge, Qt.Edge.BottomEdge}): Qt.CursorShape.SizeBDiagCursor,
    frozenset({Qt.Edge.LeftEdge}): Qt.CursorShape.SizeHorCursor,
    frozenset({Qt.Edge.RightEdge}): Qt.CursorShape.SizeHorCursor,
    frozenset({Qt.Edge.TopEdge}): Qt.CursorShape.SizeVerCursor,
    frozenset({Qt.Edge.BottomEdge}): Qt.CursorShape.SizeVerCursor,
}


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
    """客户区在屏幕上的 (x, y, w, h) —— 用 mapToGlobal，避免 frame/geometry 口径混淆。"""
    top_left = win.mapToGlobal(QPoint(0, 0))
    return top_left.x(), top_left.y(), win.width(), win.height()


def edges_at(win, gx: int, gy: int, margin: int = RESIZE_MARGIN) -> list[Qt.Edge]:
    """全局坐标 (gx, gy) 落在客户区哪几条边上（空列表 = 不在边缘）。"""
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


def cursor_for(edges: list[Qt.Edge]) -> Qt.CursorShape:
    if not edges:
        return Qt.CursorShape.ArrowCursor
    return _EDGE_CURSORS.get(frozenset(edges), Qt.CursorShape.ArrowCursor)


class FramelessInteractor:
    """无边框窗口的拖拽 + 缩放 + 光标，全部自绘。

    任何铺到窗口边缘的控件（根容器、标题栏卡片、状态栏）都把鼠标事件转发进来 ——
    都用全局坐标计算，所以谁转发都一样。
    """

    def __init__(self, window) -> None:
        self._win = window
        self._edges: list[Qt.Edge] = []
        self._moving = False
        self._press_global = QPoint()
        self._press_geo = window.geometry()

    # ── 状态查询

    @property
    def busy(self) -> bool:
        return bool(self._edges) or self._moving

    def hit_test(self, gx: int, gy: int) -> list[Qt.Edge]:
        if self._win.isMaximized() or self._win.isFullScreen():
            return []
        return edges_at(self._win, gx, gy)

    # ── 光标

    def update_cursor(self, gx: int, gy: int) -> None:
        if self.busy:
            return
        self._win.setCursor(cursor_for(self.hit_test(gx, gy)))

    # ── 事件

    def press(self, event) -> bool:
        """返回 True 表示这次按下归我们管（调用方不要再往下传）。"""
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        g = event.globalPosition().toPoint()
        self._press_global = g
        self._press_geo = self._win.geometry()
        edges = self.hit_test(g.x(), g.y())
        if edges:
            self._edges = edges
            self._moving = False
            self._win.setCursor(cursor_for(edges))
            return True
        self._edges = []
        self._moving = True
        self._grab_ratio = self._horizontal_ratio(g)
        return True

    def move(self, event) -> None:
        g = event.globalPosition().toPoint()
        if self._edges:
            self._resize_to(g)
        elif self._moving:
            self._drag_to(g)
        else:
            self.update_cursor(g.x(), g.y())

    def release(self) -> None:
        self._edges = []
        self._moving = False
        self._win.unsetCursor()

    # ── 拖拽

    def _horizontal_ratio(self, g: QPoint) -> float:
        """鼠标在窗口宽度上的相对位置 —— 从最大化还原时要保住它。"""
        w = max(1, self._win.width())
        return min(1.0, max(0.0, (g.x() - self._win.geometry().x()) / w))

    def _drag_to(self, g: QPoint) -> None:
        if self._win.isMaximized() or self._win.isFullScreen():
            self._restore_for_drag(g)
            return
        delta = g - self._press_global
        self._win.move(self._press_geo.topLeft() + delta)

    def _restore_for_drag(self, g: QPoint) -> None:
        """最大化窗口被拖动 = 还原成普通窗口、光标抓住同一条边上（Windows 行为）。"""
        win = self._win
        win.showNormal()
        size: QSize = win.size()
        x = int(g.x() - size.width() * self._grab_ratio)
        win.move(x, int(g.y() - 16))
        # 还原后重新记锚点：否则窗口会瞬间跳回原来的相对偏移
        self._press_global = g
        self._press_geo = win.geometry()

    # ── 缩放

    def _resize_to(self, g: QPoint) -> None:
        win = self._win
        geo = self._press_geo
        delta = g - self._press_global
        w0, h0 = geo.width(), geo.height()

        min_w = max(MIN_DRAG_SIZE, win.minimumWidth())
        min_h = max(MIN_DRAG_SIZE // 2, win.minimumHeight())

        w = w0
        h = h0
        if Qt.Edge.RightEdge in self._edges:
            w = w0 + delta.x()
        elif Qt.Edge.LeftEdge in self._edges:
            w = w0 - delta.x()
        if Qt.Edge.BottomEdge in self._edges:
            h = h0 + delta.y()
        elif Qt.Edge.TopEdge in self._edges:
            h = h0 - delta.y()
        w = max(min_w, w)
        h = max(min_h, h)

        # 拖左边/上边时，对边不该跟着动：被 minimumSize 钳住后也要贴着原边界
        x = geo.x() + (w0 - w) if Qt.Edge.LeftEdge in self._edges else geo.x()
        y = geo.y() + (h0 - h) if Qt.Edge.TopEdge in self._edges else geo.y()
        win.setGeometry(x, y, w, h)

    # ── 双击标题栏

    def toggle_maximized(self) -> None:
        if self._win.isMaximized():
            self._win.showNormal()
        else:
            self._win.showMaximized()


def interactor_for(widget) -> FramelessInteractor:
    """一个窗口一个 interactor（挂在窗口对象上，生命周期跟窗口走）。"""
    win = widget.window()
    it = getattr(win, "_frameless", None)
    if it is None:
        it = FramelessInteractor(win)
        win._frameless = it
    return it


class _FramelessMouseMixin:
    """把鼠标事件转给 interactor；子类只管布局，不碰几何。

    **MRO 必须写成 `class X(_FramelessMouseMixin, QWidget)`** —— 放在 QWidget 后面时
    Qt 自己的 mousePressEvent 会盖掉这里，事件静默失效（不报错，就是没反应）。
    必须开 mouseTracking：不按键时也要收到 move，否则边缘光标不会变。
    """

    def _wire_tracking(self) -> None:
        self.setMouseTracking(True)

    def mousePressEvent(self, event) -> None:
        if interactor_for(self).press(event):
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        interactor_for(self).move(event)

    def mouseReleaseEvent(self, event) -> None:
        interactor_for(self).release()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            interactor_for(self).toggle_maximized()
            return
        super().mouseDoubleClickEvent(event)


class _RootWidget(_FramelessMouseMixin, QWidget):
    """Root container — drag anywhere in the gutter, resize on the edges."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._wire_tracking()

    def paintEvent(self, event) -> None:
        # Explicitly fill BG_BASE. A bare QWidget whose stylesheet sets only
        # `background:` (no border) is NOT auto-filled by Qt — the buffer stays
        # black. Cards render because their stylesheet carries a border.
        super().paintEvent(event)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BG_BASE))


# 紧凑模式阈值（卡片可用宽度，px）。中间是回滞带，防抖。
#
# 这两个数字来自实测：常规模式布局地板约 1305、紧凑模式约 1084（随字体/DPI 会漂几像素）。
# 进入阈值取在常规地板附近 —— 偏大则标签还没必要地消失，偏小则窗口会先被布局顶住。
# 不做运行时自校准：那需要在 resizeEvent 里读 minimumSizeHint()，而 Qt 在布局激活中
# 调它是原地死锁（实测 show() 永不返回），延后到 timer 里也一样。
COMPACT_ENTER = 1295
COMPACT_LEAVE = 1310


class _TitleBarCard(_FramelessMouseMixin, QWidget):
    """Toolbar card that doubles as the frameless window's title bar.

    Drag on any non-interactive area to move (empty space, labels and separators
    are mouse-transparent so events fall through here); double-click to
    maximize/restore. Interactive children (buttons, combos) keep their own events.

    紧凑模式由卡片自己做：谁更清楚"挤不挤得下"是它，不是窗口。清单由 toolbar 填
    （`_compact_hide` / `_compact_combos`），这里只负责按宽度开关。
    """

    _compact_hide: list = []          # 窄窗口下隐藏的装饰控件（标签 / 分隔线）
    _compact_combos: list = []        # (下拉, 常规宽度)
    _compact: bool | None = None

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._wire_tracking()

    def apply_compact(self, compact: bool) -> None:
        """幂等：只有状态真变化时才动控件（避免 resize 抖动）。"""
        if self._compact is compact:
            return
        self._compact = compact
        for w in self._compact_hide:
            w.setVisible(not compact)
        for combo, normal_w in self._compact_combos:
            combo.setFixedWidth(72 if compact else normal_w)
        lay = self.layout()
        if lay is not None:
            lay.setSpacing(SPACE_2 if compact else SPACE_3)

    def available_width(self) -> int:
        """真正能用的宽度。

        不能只看 `self.width()`：布局挤不下时 Qt 仍会把卡片撑到自身最小宽度
        （溢出父容器），这个"假宽"会骗过阈值判定 —— 退出紧凑 → 又溢出 → 无限振荡，
        实测直接把 show() 卡死。取 min(自身, 父容器) 才是可用宽。
        """
        parent = self.parentWidget()
        return self.width() if parent is None else min(self.width(), parent.width())

    def _apply_decision(self, width: int | None = None) -> None:
        """按可用宽度决定是否进紧凑模式（带 15px 回滞，避免在阈值上抖）。"""
        enter, leave = self.thresholds()
        w = self.available_width() if width is None else width
        if self._compact is None:
            self.apply_compact(w < enter)
        elif self._compact and w >= leave:
            self.apply_compact(False)
        elif not self._compact and w < enter:
            self.apply_compact(True)

    def thresholds(self) -> tuple[int, int]:
        """(进入阈值, 退出阈值)。"""
        return COMPACT_ENTER, COMPACT_LEAVE

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_decision()


class _StatusBar(_FramelessMouseMixin, QStatusBar):
    """状态栏铺满窗口底边 —— 底边的缩放/光标由它自己转发。

    为什么不用 `installEventFilter(窗口)`：PyQt 会让被过滤的 QObject 一直活着
    （窗口 wrapper 散了 C++ 对象也不析构），`destroyed` 再也不触发 → worker 收尾钩子
    失效、线程比窗口活得久（正好撞上 CI 的原生崩溃护栏）。继承是安全的那条路。
    """
