"""Output-channel selector UI — button text, grouped menu, status-bar field.

Extracted from main_window.py as a mixin. Expected attributes/props on the host
window: ``_playback`` (PlaybackEngine), ``_settings``, ``_output_btn``,
``_output_menu``, ``_output_label``, ``_status_label``, ``_output_entries``,
``_output_actions``, ``_tr()``.

The rules this file encodes (why they look the way they do) live in
docs/architecture/frontend.md — fixed button size, mode-first label, protocol in
the menu header, text-prefix check mark, no per-character elide in the status bar.
"""

from __future__ import annotations

from spectra.backend.output_devices import (
    ChannelCapability, OutputChannel, elide, parse_key, resolve_channel,
)
from spectra.frontend.styles import SIDE
from spectra.frontend.workers import _ProbeWorker, _start_worker, safe_slot


class OutputChannelMixin:
    """Output-channel selector; see module docstring."""

    _OUTPUT_TR_EN = {"系统": "System", "共享": "Shared", "独占": "Exclusive",

                     "WASAPI": "WASAPI", "回退": "fallback", "不可用": "unavailable",

                     "系统声音（默认输出设备）": "System sound (default device)",

                     "WASAPI（共享 / 独占）": "WASAPI (shared / exclusive)"}

    _OUTPUT_BTN_W = 220       # 固定尺寸：文案变短也不能缩

    _OUTPUT_MENU_W = 340      # 展开列表固定宽度

    _OUTPUT_MENU_PAD = 36     # QMenu padding 4*2 + item 内边距 10+18 —— 行宽预算



    def _setup_output_selection(self) -> None:

        entries = list(self._playback.available_channels())

        self._output_entries = entries

        key = str(self._settings.value("output_channel", "") or "")

        stored = resolve_channel(entries, *parse_key(key)) if key else None

        chosen = stored or (entries[0] if entries else None)

        self._rebuild_output_menu(entries, chosen)

        if chosen is None:

            self._output_btn.setEnabled(False)

            return

        # 先按上次选的通道挂上（不探测），再触发启动探测一次

        self._apply_output(ChannelCapability(channel=chosen, ok=True, dtype="float32", probed=False))

        self._probe_worker = _ProbeWorker(self._playback, chosen)

        self._probe_worker.ready.connect(self._on_probe_result)

        _start_worker(self._probe_worker, self)

    def _rebuild_output_menu(self, entries, current) -> None:

        if self._output_menu is None:

            return

        menu = self._output_menu

        menu.clear()

        self._output_actions = {}

        # 分组表头按协议走（系统声音 / WASAPI），行里只写模式 + 设备名

        groups = (

            (self._tr("系统声音（默认输出设备）"), lambda e: e.mode == "system"),

            (self._tr("WASAPI（共享 / 独占）"), lambda e: e.mode != "system"),

        )

        for header, pick in groups:

            group = [e for e in entries if pick(e)]

            if not group:

                continue

            menu.addSection(header)

            for e in group:

                act = menu.addAction("")

                act.setCheckable(True)

                act.setData(e)

                cap = self._playback.cached_capability(e)

                unavailable = cap is not None and not cap.ok

                act.setEnabled(not unavailable)

                act.setText(self._row_text(e, checked=current is not None and e.key == current.key,

                                          unavailable=unavailable))

                act.triggered.connect(lambda _=False, ch=e: self._choose_output(ch))

                self._output_actions[e.key] = act

    def _row_text(self, ch: OutputChannel, *, checked: bool, unavailable: bool) -> str:

        """菜单行：协议 + 模式 + 设备名（协议写进行里，扫一眼就能看出系统 vs WASAPI）。



        系统行附注它实际走的 host API；缩字只吃设备名 —— 协议和「不可用」在行头部。

        """

        notes = []

        if ch.mode == "system":

            notes.append(ch.host_api)

        if unavailable:

            notes.append(self._tr("不可用"))

        text = ch.menu_label(tr=self._tr, note=" ".join(notes) or None)

        fm = self._output_menu.fontMetrics()

        # 勾算进宽度预算 —— 不然加 "✓ " 后就超菜单宽

        text = self._fit_text(fm, ("✓ " if checked else "") + text, self._OUTPUT_MENU_W - self._OUTPUT_MENU_PAD)

        return text

    @safe_slot

    def _choose_output(self, channel: OutputChannel) -> None:

        self._settings.setValue("output_channel", channel.key)

        cap = self._playback.capability(channel)     # 缓存命中则不再开流

        self._apply_output(cap)

    @safe_slot

    def _on_probe_result(self, cap) -> None:

        if cap is not None:

            self._apply_output(cap)

    @safe_slot

    def _on_output_ready(self, info) -> None:

        # 引擎实际生效的通道可能不等于菜单里点的那条（独占失败回退）→ 以 info 为准

        if info is None or info.channel is None:

            return

        for key, act in self._output_actions.items():

            act.setChecked(key == info.channel.key)

        self._render_output_text()

    def _current_output_channel(self) -> OutputChannel | None:

        info = getattr(self._playback, "info", None)

        if info is not None and getattr(info, "channel", None) is not None:

            return info.channel

        ch = getattr(self._playback, "channel", None)

        # 没有真设备时引擎给 None；测试替身可能给别的 —— 只认 OutputChannel

        return ch if isinstance(ch, OutputChannel) else None

    def _apply_output(self, cap) -> None:

        if cap is None or cap.channel is None:

            return

        if cap.probed:

            self._playback.select_output(cap.channel)

        else:

            self._playback.use_channel(cap.channel)

        ch = cap.channel

        for key, act in self._output_actions.items():

            row = act.data()

            checked = key == ch.key

            cached = self._playback.cached_capability(row)

            unavailable = cached is not None and not cached.ok

            act.setChecked(checked)

            act.setEnabled(not unavailable)

            act.setText(self._row_text(row, checked=checked, unavailable=unavailable))

        self._render_output_text()

    def _fit_text(self, fm, text: str, px: int) -> str:

        """按像素宽度缩（elide），装不下就缩字段本身，不会掉协议。"""

        if fm.horizontalAdvance(text) <= px:

            return text

        chars = max(6, int(px / max(1, int(fm.averageCharWidth()))))

        while chars > 6:

            t = elide(text, chars)

            if fm.horizontalAdvance(t) <= px:

                return t

            chars -= 1

        return elide(text, 6)

    def _render_output_text(self) -> None:

        ch = self._current_output_channel()

        if ch is None:

            if self._output_btn is not None:

                self._output_btn.setText("")

            if self._output_label is not None:

                self._output_label.setText("")

            return

        info = self._playback.info

        suffix = f" · {self._tr('回退')}" if (info is not None and info.fallback_from is not None) else ""



        # 按钮：模式 + 全名（协议在菜单表头 / 状态栏里），缩字只吃名字；tooltip 给协议 + 全名

        if self._output_btn is not None:

            fm = self._output_btn.fontMetrics()

            label = ch.button_label(tr=self._tr,

                                    fallback=info is not None and info.fallback_from is not None)

            self._output_btn.setText(self._fit_text(fm, label, self._OUTPUT_BTN_W - 24))

            self._output_btn.setToolTip(ch.status_text(full=True, tr=self._tr) + suffix)



        if self._output_label is None:

            return

        fm = self._output_label.fontMetrics()

        full = ch.status_text(full=True, tr=self._tr) + suffix

        narrow = ch.status_text(full=False, tr=self._tr)

        # 宽度不够就缩到只剩协议（独占的「独占」标记在 narrow 里 —— 它意味着静音其他应用）。

        # 不逐字符 elide：字缩到中间会把「独占」切掉，而且结果取决于字体/DPI，不可复现。

        spare = fm.horizontalAdvance(self._status_label.text()) + 2 * SIDE + 16

        budget_px = max(80, self.width() - spare)

        self._output_label.setText(full if fm.horizontalAdvance(full) <= budget_px else narrow)
