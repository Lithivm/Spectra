"""FloatAnim 语义钉 —— 已经踩过两个坑：复用动画对象没 rebind 会跑旧闭包；
末帧不精确落地会让缩放/淡化停在差一点的位置。
"""

from __future__ import annotations

import sys

import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication(sys.argv)


class TestFloatAnim:
    def test_ticks_and_lands_exactly_on_end_value(self, app):
        from spectra.frontend.anim import FloatAnim
        seen: list[float] = []
        done: list[bool] = []
        anim = FloatAnim(10, seen.append, lambda: done.append(True))

        anim.start_from(0.0, 1.0)
        QTest.qWait(300)

        assert done == [True]
        assert seen[-1] == 1.0          # 末帧精确落地
        assert anim.endValue() == 1.0

    def test_start_from_uses_given_origin(self, app):
        from spectra.frontend.anim import FloatAnim
        seen: list[float] = []
        anim = FloatAnim(10, seen.append)

        anim.start_from(0.4, 1.0)
        QTest.qWait(300)

        assert seen[0] >= 0.4           # 不跳变回 0
        assert seen[-1] == pytest.approx(1.0)

    def test_rebind_replaces_callbacks(self, app):
        """复用同一动画对象时必须 rebind，否则新闭包不会生效。"""
        from spectra.frontend.anim import FloatAnim
        old_ticks: list[float] = []
        new_ticks: list[float] = []
        finished: list[str] = []
        anim = FloatAnim(10, old_ticks.append, lambda: finished.append("old"))

        anim.rebind(on_tick=new_ticks.append, on_finish=lambda: finished.append("new"))
        anim.start_from(0.0, 1.0)
        QTest.qWait(300)

        assert old_ticks == []
        assert new_ticks and new_ticks[-1] == 1.0
        assert finished == ["new"]

    def test_runtimeerror_in_tick_stops_animation(self, app):
        """owner 的 C++ 对象中途被删 —— 不能把异常抛回 Qt 事件循环。"""
        from spectra.frontend.anim import FloatAnim

        def boom(_v):
            raise RuntimeError("widget deleted")

        anim = FloatAnim(50, boom)
        anim.start_from(0.0, 1.0)
        QTest.qWait(120)

        assert anim.state() == anim.State.Stopped
