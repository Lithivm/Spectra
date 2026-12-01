"""Main application window — modern AI product aesthetic."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from typing import Any

from PyQt6.QtCore import QEvent, QThread, QSettings, Qt, QTimer
from PyQt6.QtGui import (
    QDragEnterEvent, QDropEvent, QFontMetrics,
)

from spectra.frontend.fonts import mono_font
from spectra.frontend.icons import icon_dpr, render_icon
from PyQt6.QtWidgets import (
    QFileDialog, QHBoxLayout, QVBoxLayout,
    QLabel, QMainWindow, QMessageBox, QWidget,
    QToolButton, QMenu, QSizePolicy, QGridLayout,
)


from spectra.frontend.output_channel import OutputChannelMixin
from spectra.frontend.toolbar import ToolbarMixin
from spectra.frontend.playback_engine import PlaybackEngine
from spectra.frontend.slider import _PlaybackSlider
from spectra.frontend.window_chrome import _card, _RootWidget, handle_frameless_press
from spectra.frontend.workers import (
    _BatchWorker, _LoadWorker, _PreloadWorker, _ProbeWorker, _QualityWorker,
    _SpectrumWorker, _shutdown_worker, _start_worker, safe_slot,
)
from spectra.backend import is_audio_file, SUPPORTED_EXTENSIONS
from spectra.backend.output_devices import OutputChannel

logger = logging.getLogger(__name__)
from spectra.frontend.metadata_panel import MetadataPanel
from spectra.frontend.axes import _ColorBarWidget, _XAxisWidget, _YAxisWidget
from spectra.frontend.spectrogram_widget import SpectrogramGLWidget
from spectra.frontend.waveform_widget import WaveformWidget
from spectra.frontend.styles import (
    BG_BASE, BG_CANVAS, BG_SURFACE, BORDER_MID, BORDER_SUB,
    CARD_INSET, CORNER_LG, CORNER_SM, FONT_MONO, FONT_UI, FS_LG,
    FS_MD, FS_SM, MIN_WINDOW_H, MIN_WINDOW_W, SIDE, SPACE_2,
    SPACE_3, TEXT_DIM, TEXT_PRI, TEXT_SEC,
    combo_qss,
)

from spectra.lang import t, toggle_lang, on_lang_change

if TYPE_CHECKING:
    from spectra.backend.core import AudioAnalyzer

APP_STYLESHEET = f"""
* {{
    font-family: {FONT_UI};
}}
QMainWindow {{
    background-color: {BG_BASE};
}}
QWidget {{
    background-color: transparent;
    color: {TEXT_PRI};
    font-size: {FS_MD}px;
}}
QStatusBar {{
    background-color: {BG_SURFACE};
    color: {TEXT_SEC};
    border-top: 1px solid {BORDER_SUB};
    font-size: {FS_SM}px;
    font-family: {FONT_MONO};
    padding: 0 {SPACE_3}px;
}}
QStatusBar QLabel {{
    color: {TEXT_SEC};
    font-size: {FS_SM}px;
    font-family: {FONT_MONO};
}}
{combo_qss()}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    border: none;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_MID};
    border-radius: 4px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: {TEXT_DIM};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QLabel {{
    color: {TEXT_SEC};
    background: transparent;
}}
"""

# ── worker 生命周期 ────────────────────────────────────────────────
# QThread 的 wrapper 被 GC 时 sip 会直接 ~QThread —— 线程还在跑就析构是原生崩溃
# （access violation，不是 Python 异常）。测试/关窗时窗口对象说散就散，而 preload
# 里 librosa 的 import 要几秒，所以必须把 wrapper 钉到 thread 结束。
class MainWindow(QMainWindow, ToolbarMixin, OutputChannelMixin):
    def __init__(self, settings: Any | None = None, playback: Any | None = None) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.setMinimumSize(MIN_WINDOW_W, MIN_WINDOW_H)
        self._title = "Spectra"
        self._current_path: Path | None = None
        self._spectrum_worker: _SpectrumWorker | None = None
        self._quality_worker: _QualityWorker | None = None
        self._load_worker: _LoadWorker | None = None
        self._batch_worker: _BatchWorker | None = None
        self._batch_results: list[dict] = []
        self._wave: WaveformWidget | None = None
        self._spec: SpectrogramGLWidget | None = None
        self._y_axis: _YAxisWidget | None = None
        self._x_axis: _XAxisWidget | None = None
        self._colorbar: _ColorBarWidget | None = None
        self._meta: MetadataPanel | None = None
        self._analyzer: AudioAnalyzer | None = None
        self._current_palette = "spectra"
        self._fft_size = 8192
        self._mode = "standard"

        self._slider_dragging = False
        self._logo_ok = False  # brand logo loaded from assets/logo.png

        # 输出通道（展开列表 + 状态栏 + 持久化）。持久化存的是 host API 名 + 设备名 + 模式，
        # 不是 index —— 索引是机器相关的、拔插设备就会重排。
        self._settings = settings if settings is not None else QSettings("Spectra", "Spectra")
        self._output_entries: list[OutputChannel] = []
        self._output_actions: dict[str, Any] = {}
        self._output_btn: QToolButton | None = None
        self._output_menu: QMenu | None = None
        self._output_label: QLabel | None = None
        self._probe_worker: _ProbeWorker | None = None

        self._playback = playback if playback is not None else PlaybackEngine(self)
        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(30)
        self._playback_timer.timeout.connect(self._on_playback_tick)
        self._playback_timer.start()

        self.setStyleSheet(APP_STYLESHEET)
        self._setup_ui()
        self._setup_output_selection()

        # Background preload: warm up heavy libraries while user sees the window
        self._preload_worker = _PreloadWorker()
        self._preload_worker.ready.connect(
            lambda: logger.debug("Preload complete"))
        _start_worker(self._preload_worker, self)

    def _setup_ui(self) -> None:
        self.setWindowTitle(self._title)
        self.resize(1440, 880)
        self.menuBar().setVisible(False)
        self._create_statusbar()

        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        root = _RootWidget()
        root.setStyleSheet(f"background: {BG_BASE};")
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(SPACE_3, SPACE_3, SPACE_3, SPACE_3)
        root_layout.setSpacing(SPACE_3)

        # 顶部工具条 — 贯穿整个窗口宽度，右侧按钮落在窗口右边缘
        root_layout.addWidget(self._make_toolbar())

        # 下部：左侧卡片 + 右侧元数据面板
        bottom_layout = QHBoxLayout()
        bottom_layout.setSpacing(SPACE_3)
        bottom_layout.setContentsMargins(0, 0, 0, 0)

        # 左侧
        left_layout = QVBoxLayout()
        left_layout.setSpacing(SPACE_3)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # 波形卡片 — left/right margins align with spectrogram (y-axis + colorbar)
        wave_card = _card()
        wave_card.setFixedHeight(130)
        wl = QVBoxLayout(wave_card)
        wl.setContentsMargins(SIDE + CARD_INSET, CARD_INSET, SIDE + CARD_INSET, CARD_INSET)
        self._wave = WaveformWidget()
        wl.addWidget(self._wave)
        left_layout.addWidget(wave_card)

        # 频谱卡片 — 内衬 well（_inner: bg=BG_CANVAS，视觉沉入）
        spec_card = _card()
        sl = QVBoxLayout(spec_card)
        sl.setContentsMargins(CARD_INSET, CARD_INSET, CARD_INSET, CARD_INSET)
        sl.setSpacing(0)

        # 内衬 well：_inner 承载 grid，bg=BG_CANVAS（视觉"沉入"卡片）
        _inner = QWidget()
        _inner.setObjectName("spec_well")
        _inner.setStyleSheet(
            f"background-color: {BG_CANVAS}; border-radius: {CORNER_LG - CARD_INSET}px;")

        # ---- Grid: filename | Y-axis | spectrogram | colorbar | X-axis ----
        _grid = QGridLayout()
        _grid.setContentsMargins(0, 0, 0, 0)
        _grid.setSpacing(0)

        _grid.setColumnMinimumWidth(0, SIDE)
        _grid.setColumnStretch(0, 0)
        _grid.setColumnStretch(1, 1)
        _grid.setColumnMinimumWidth(2, 36)
        _grid.setColumnStretch(2, 0)

        _grid.setRowMinimumHeight(0, SIDE)
        _grid.setRowStretch(0, 0)
        _grid.setRowStretch(1, 1)
        _grid.setRowMinimumHeight(2, 20)  # slider row
        _grid.setRowStretch(2, 0)
        _grid.setRowMinimumHeight(3, SIDE)
        _grid.setRowStretch(3, 0)

        # NOTE: SIDE is imported from spectra.frontend.styles — single source of truth
        self._filename_widget = QLabel()
        self._filename_widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._filename_widget.setStyleSheet(
            f"color: {TEXT_SEC}; font-size: {FS_SM}px; font-family: {FONT_MONO};"
            f" background: transparent;")
        _grid.addWidget(self._filename_widget, 0, 0, 1, 3)

        # Row 1
        self._y_axis = _YAxisWidget()
        self._y_axis.setFixedWidth(SIDE)
        _grid.addWidget(self._y_axis, 1, 0)

        self._spec = SpectrogramGLWidget()
        self._spec.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        _grid.addWidget(self._spec, 1, 1)

        # 空态提示（叠加在声谱图上，鼠标事件穿透；加载开始后隐藏）
        self._empty_hint = QLabel()
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._empty_hint.setStyleSheet(
            f"color: {TEXT_SEC}; font-size: {FS_LG}px; background: transparent; border: none;")
        self._empty_hint.setText(
            t("把音频文件拖到这里\n或按 Ctrl+O 打开",
              "Drop an audio file here\nor press Ctrl+O"))
        _grid.addWidget(self._empty_hint, 1, 1)

        self._colorbar = _ColorBarWidget()
        self._colorbar.setFixedWidth(SIDE)
        _uc, _cp, _cl, _cs = self._spec.get_curve_params()
        self._colorbar.set_data(self._spec._lut_np, use_curve=_uc,
                                curve_power=_cp, curve_lo=_cl, curve_span=_cs)
        _grid.addWidget(self._colorbar, 1, 2)

        # Row 2: X-axis spans all 3 columns, data offset-aligned to spectrogram
        self._x_axis = _XAxisWidget()
        self._x_axis.setFixedHeight(SIDE)
        _grid.addWidget(self._x_axis, 3, 0, 1, 3)

        _inner.setLayout(_grid)
        sl.addWidget(_inner, 0)

        left_layout.addWidget(spec_card, stretch=1)

        bottom_layout.addLayout(left_layout, stretch=3)

        # 右侧元数据面板 — 从工具条下方开始，与左列顶部对齐
        self._meta = MetadataPanel()
        self._meta.setFixedWidth(310)
        bottom_layout.addWidget(self._meta)

        root_layout.addLayout(bottom_layout, stretch=1)

        self._spec.set_palette("spectra")

        # Floating cursor info label — child of spec_card, positioned at cursor x
        self._cursor_label = QLabel(spec_card)
        self._cursor_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _cursor_font = mono_font(FS_SM)
        self._cursor_label.setFont(_cursor_font)
        # 定宽：读数位数变化时框不抖（按最长模板量一次）
        self._cursor_label.setMinimumWidth(
            QFontMetrics(_cursor_font).horizontalAdvance("00:00.0 · 00.0 kHz · -000.0 dB") + 2 * SPACE_2)
        self._cursor_label.setStyleSheet(
            f"color: {TEXT_PRI}; font-size: {FS_SM}px; font-family: {FONT_MONO};"
            f" background: transparent; border: 1px solid {BORDER_MID};"
            f" border-radius: {CORNER_SM}px; padding: 2px {SPACE_2}px;"
        )
        self._cursor_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._cursor_label.hide()

        # Playback slider — spans all columns; track inset by SIDE (see paintEvent)
        self._progress_slider = _PlaybackSlider()
        self._progress_slider.setFixedHeight(20)
        self._progress_slider.sliderPressed.connect(self._on_slider_pressed)
        self._progress_slider.sliderReleased.connect(self._on_slider_released)
        self._progress_slider.valueChanged.connect(self._on_slider_changed)
        _grid.addWidget(self._progress_slider, 2, 0, 1, 3)

        self._playback.state_changed.connect(self._on_playback_state)
        self._playback.output_ready.connect(self._on_output_ready)
        self._slider_dragging = False
        self._was_playing_before_drag = False
        self._status_flash_timer: QTimer | None = None

        # Cursor coordinate info — floating label above spectrogram
        self._spec.cursor_info.connect(self._on_cursor_info)
        self._spec.cursor_left.connect(self._on_cursor_left)
        self._spec.view_changed.connect(self._on_view_changed)

        on_lang_change(self._retranslate)

    # ------------------------------------------------------------------
    # 输出通道：展开列表 + 状态栏 + 持久化 + 启动自动探测一次
    # ------------------------------------------------------------------
    # 输出通道文案里的固定术语（后端只认中文键，翻译在这里接）

    def _tr(self, zh: str) -> str:
        return t(zh, self._OUTPUT_TR_EN.get(zh, zh))

    def _on_palette_changed(self, name: str) -> None:
        self._current_palette = name
        if self._spec:
            self._spec.set_palette(name)
            if self._colorbar:
                _uc, _cp, _cl, _cs = self._spec.get_curve_params()
                self._colorbar.set_data(self._spec._lut_np, use_curve=_uc,
                                        curve_power=_cp, curve_lo=_cl, curve_span=_cs)

    @safe_slot
    def _on_mode_changed(self, mode: str) -> None:
        self._mode = mode
        self._fft_combo.setEnabled(mode != "multi")
        # 光判 _current_path 不够：加载中/加载失败时 _current_path 已设而 _analyzer
        # 仍是 None，_reload_spectrum 读 self._analyzer.filepath 会 AttributeError
        if self._current_path and self._analyzer is not None:
            self._reload_spectrum()

    def _on_yscale_changed(self, scale: str) -> None:
        if self._spec:
            self._spec._on_yscale_changed(scale)
            if self._y_axis and self._spec.frequencies is not None:
                self._y_axis.set_data(self._spec.frequencies, scale,
                                      self._spec._view_f0, self._spec._view_f1)

    @safe_slot
    def _on_fft_size_changed(self, size_str: str) -> None:
        self._fft_size = int(size_str)
        if self._current_path and self._analyzer is not None:
            self._reload_spectrum()

    def _reload_spectrum(self) -> None:
        """Re-run only the spectrogram (streaming or not); skip quality & file I/O."""
        self._cancel_spectrum()
        if self._mode == "standard":
            # Clear cache so the scroll-fill animation always plays
            self._analyzer.invalidate_cache("standard", self._fft_size)
            self._spec.hide_progress()
            self._spectrum_worker = _SpectrumWorker(self._analyzer, self._fft_size, self._mode)
            self._spectrum_worker.stream_init.connect(self._on_stream_init)
            self._spectrum_worker.stream_block.connect(self._on_stream_block)
            self._spectrum_worker.stream_done.connect(self._on_stream_done)
            self._spectrum_worker.result_ready.connect(self._on_spectrum_done)
        else:
            self._spec.show_progress()
            self._spectrum_worker = _SpectrumWorker(self._analyzer, self._fft_size, self._mode)
            self._spectrum_worker.result_ready.connect(self._on_spectrum_done)
            self._spectrum_worker.fading.connect(lambda: self._spec.hide_progress())
        _start_worker(self._spectrum_worker, self)

    def _on_open_file(self) -> None:
        formats = sorted(SUPPORTED_EXTENSIONS)
        path_list, _ = QFileDialog.getOpenFileNames(
            self, t("选择音频文件（可多选）", "Select Audio File(s)"), str(Path.home()),
            "Audio Files (" + " ".join(f"*{ext}" for ext in formats) + ")"
        )
        if len(path_list) == 1:
            self._load_file(Path(path_list[0]))
        elif len(path_list) > 1:
            self._start_batch_analysis([Path(p) for p in path_list])

    @safe_slot
    def _on_spectrum_done(self, freqs: Any, times: Any, db: Any, mode: str = "multi") -> None:
        self._spec.set_audio({
            'spectrogram': db,
            'fft_freqs': freqs,
            'times': times,
            'start_time': 0.0,
            'duration': self._analyzer.duration,
            'sample_rate': self._analyzer.sample_rate,
            'mode': mode,
        })
        self._spec.hide_progress()
        self._y_axis.set_data(freqs, self._spec._yscale_mode,
                              self._spec._view_f0, self._spec._view_f1)
        self._x_axis.set_data(self._analyzer.duration,
                              self._spec._view_t0, self._spec._view_t1)
        _uc, _cp, _cl, _cs = self._spec.get_curve_params()
        self._colorbar.set_data(self._spec._lut_np, use_curve=_uc,
                                curve_power=_cp, curve_lo=_cl, curve_span=_cs)

    @safe_slot
    def _on_stream_init(self, freqs: np.ndarray, total_cols: int, duration: float) -> None:
        n_freqs = freqs.shape[0] if freqs is not None else 1025
        self._spec.begin_stream(n_freqs, total_cols, freqs, duration)
        self._y_axis.set_data(freqs, self._spec._yscale_mode,
                              self._spec._view_f0, self._spec._view_f1)
        self._x_axis.set_data(duration,
                              self._spec._view_t0, self._spec._view_t1)
        _uc, _cp, _cl, _cs = self._spec.get_curve_params()
        self._colorbar.set_data(self._spec._lut_np, use_curve=_uc,
                                curve_power=_cp, curve_lo=_cl, curve_span=_cs)

    @safe_slot
    def _on_stream_block(self, c0: int, blk: np.ndarray) -> None:
        self._spec.push_block(c0, blk)

    @safe_slot
    def _on_stream_done(self, freqs: np.ndarray, times: np.ndarray, full_db: np.ndarray) -> None:
        self._spec.end_stream(full_db)

    def _load_file(self, path: Path) -> None:
        """Kick off background audio load — non-blocking."""
        self._cancel_load()
        self._cancel_spectrum()
        self._cancel_quality()

        self._current_path = path
        self._spec.show_progress()
        self._empty_hint.hide()

        self._load_worker = _LoadWorker(path)
        self._load_worker.loaded.connect(self._on_load_done)
        self._load_worker.error.connect(self._on_load_error)
        _start_worker(self._load_worker, self)

    @safe_slot
    def _on_load_done(self) -> None:
        """Audio loaded — wire up quality, waveform, and spectrum workers."""
        # 用 sender() 取 worker：_cancel_load 已置 None 并 disconnect，但队列里已投递的
        # 事件仍可能送达 → 读 self._load_worker.analyzer 会 None.analyzer
        worker = self.sender() or self._load_worker
        if worker is None:
            return
        analyzer = getattr(worker, "analyzer", None)
        if analyzer is None:
            return
        old_load = worker
        if self._load_worker is worker:
            self._load_worker = None
        self._hold_ref(old_load)
        self._analyzer = analyzer

        t0 = time.perf_counter()
        self._meta.load_metadata(analyzer)
        logger.debug("元数据: %.2fs", time.perf_counter() - t0)

        self._quality_worker = _QualityWorker(analyzer)
        self._quality_worker.result_ready.connect(self._on_quality_done)
        _start_worker(self._quality_worker, self)

        t0 = time.perf_counter()
        self._wave.set_audio(
            analyzer.waveform,
            analyzer.sample_rate,
            analyzer.duration,
        )
        logger.debug("波形渲染: %.2fs", time.perf_counter() - t0)

        # 播放走真立体声：analyzer.data 是 (channels, samples)，不是 mixdown。
        # 波形显示仍用 analyzer.waveform（单声道折叠，显示上更直观）。
        self._playback.load(analyzer.data, analyzer.sample_rate)
        self._progress_slider.setRange(0, 1000)
        self._progress_slider.setValue(0)

        path = analyzer.filepath
        self.setWindowTitle(f"Spectra  —  {path.name}")
        self._status_label.setText(
            f"{path.name}  ·  {analyzer.sample_rate/1000:.1f} kHz  ·  "
            f"{int(analyzer.duration)//60}m{int(analyzer.duration)%60}s"
        )
        self._filename_widget.setText(path.name)

        self._spectrum_worker = _SpectrumWorker(analyzer, self._fft_size, self._mode)
        if self._mode == "standard":
            self._spec.hide_progress()
            self._spectrum_worker.stream_init.connect(self._on_stream_init)
            self._spectrum_worker.stream_block.connect(self._on_stream_block)
            self._spectrum_worker.stream_done.connect(self._on_stream_done)
            self._spectrum_worker.result_ready.connect(self._on_spectrum_done)
        else:
            self._spectrum_worker.result_ready.connect(self._on_spectrum_done)
            self._spectrum_worker.fading.connect(lambda: self._spec.hide_progress())
        _start_worker(self._spectrum_worker, self)

    @safe_slot
    def _on_load_error(self, msg: str) -> None:
        # 同 _on_load_done：只能用 sender() 取 worker（属性可能已被 _cancel_load 置 None）
        worker = self.sender() or self._load_worker
        if worker is not None:
            if self._load_worker is worker:
                self._load_worker = None
            self._hold_ref(worker)
        self._spec.hide_progress()
        path = self._current_path
        # 加载失败后不再保留路径，否则改 mode/FFT 会去重算一个不存在的数据集
        self._current_path = None
        QMessageBox.critical(self, t("错误", "Error"),
                             t(f"无法加载:\n{path.name if path else msg}",
                               f"Cannot load:\n{path.name if path else msg}"))

    def _cancel_spectrum(self) -> None:
        if self._spectrum_worker is not None:
            old = self._spectrum_worker
            self._spectrum_worker = None
            old.requestInterruption()
            for sig in (old.stream_init, old.stream_block, old.stream_done,
                         old.result_ready, old.fading):
                try:
                    sig.disconnect()
                except TypeError:
                    pass  # signal was never connected
            self._hold_ref(old)

    def _cancel_quality(self) -> None:
        if self._quality_worker is not None:
            old = self._quality_worker
            self._quality_worker = None
            old.requestInterruption()
            for sig in (old.result_ready, old.progress):
                try:
                    sig.disconnect()
                except TypeError:
                    pass  # signal was never connected
            self._hold_ref(old)

    def _cancel_load(self) -> None:
        if self._load_worker is not None:
            old = self._load_worker
            self._load_worker = None
            old.requestInterruption()
            for sig in (old.loaded, old.error):
                try:
                    sig.disconnect()
                except TypeError:
                    pass  # signal was never connected
            self._hold_ref(old)

    def _hold_ref(self, worker: QThread) -> None:
        """Keep *worker* Python wrapper alive so GC can't __del__+wait()
        a live C++ thread. Automatically cleaned up on finished."""
        if not hasattr(self, '_zombies'):
            self._zombies: list[QThread] = []
        if worker is None:
            return
        if worker.isRunning() and worker not in self._zombies:
            self._zombies.append(worker)
            # worker.finished 现在就是 QThread 的真信号（QThread.finished 无参），
            # 自定义结果信号已改名 result_ready/results_ready，不再遮蔽它。
            worker.finished.connect(lambda w=worker: self._remove_zombie(w))

    def _remove_zombie(self, worker: QThread) -> None:
        try:
            self._zombies.remove(worker)
        except (RuntimeError, ValueError):
            pass

    def _on_playback_tick(self) -> None:
        """Update slider position from DAC."""
        if not self._playback.is_playing or self._slider_dragging:
            return
        pos = self._playback.get_position()
        dur = self._analyzer.duration if self._analyzer else 0
        if dur > 0:
            self._progress_slider.setValue(int(pos / dur * 1000))
            # 同步声谱光标到播放位置（鼠标不在声谱区时）
            self._spec.update_playback_cursor(pos)

    def _on_playback_toggle(self) -> None:
        self._playback.toggle()

    def _on_playback_state(self, state: str) -> None:
        actual = self._playback.state
        if actual == "playing":
            self._play_btn.setIcon(render_icon("pause", 18, dpr=icon_dpr()))
        else:
            self._play_btn.setIcon(render_icon("play", 18, dpr=icon_dpr()))
            if actual == "stopped":
                self._progress_slider.setValue(0)
            # 停止/暂停时，若鼠标不在声谱区，清除光标
            if self._spec.stop_playback_cursor():
                self._cursor_label.hide()
                self._filename_widget.show()

    def _on_slider_pressed(self) -> None:
        self._slider_dragging = True
        self._was_playing_before_drag = self._playback.is_playing
        if self._was_playing_before_drag:
            self._playback.pause()

    def _on_slider_released(self) -> None:
        self._slider_dragging = False
        dur = self._analyzer.duration if self._analyzer else 0
        if dur > 0:
            secs = self._progress_slider.value() / 1000.0 * dur
            if self._was_playing_before_drag:
                self._playback.seek(secs)
                self._playback.play()
            else:
                self._playback.track_position(secs)

    def _on_slider_changed(self, value: int) -> None:
        if self._slider_dragging:
            dur = self._analyzer.duration if self._analyzer else 0
            if dur > 0:
                secs = self._progress_slider.value() / 1000.0 * dur
                self._playback.track_position(secs)
                self._spec.update_playback_cursor(secs)

    @safe_slot
    def _on_view_changed(self) -> None:
        """Sync axis widgets and slider with spectrogram view window."""
        spec = self._spec
        if self._spec.frequencies is not None:
            self._y_axis.set_data(spec.frequencies, spec._yscale_mode,
                                  spec._view_f0, spec._view_f1)
        if self._analyzer:
            self._x_axis.set_data(self._analyzer.duration,
                                  spec._view_t0, spec._view_t1)
        self._progress_slider.set_view_range(spec._view_t0, spec._view_t1)

    @safe_slot
    def _on_cursor_info(self, time_s: float, freq: float, db: float, px: int) -> None:
        """Show cursor coordinates in floating label above spectrogram."""
        if freq >= 1000:
            freq_str = f"{freq / 1000:.2f} kHz"
        else:
            freq_str = f"{freq:.1f} Hz"
        if time_s < 1:
            time_str = f"{time_s * 1000:.1f} ms"
        elif time_s < 60:
            time_str = f"{time_s:.3f} s"
        else:
            m = int(time_s // 60)
            s = time_s % 60
            time_str = f"{m}m{s:05.2f}s"
        text = f"{time_str}  ·  {freq_str}  ·  {db:.1f} dB"
        self._cursor_label.setText(text)
        self._cursor_label.adjustSize()
        # Position: center on cursor x, vertically centered in filename row
        lw = self._cursor_label.width()
        label_x = SIDE + CARD_INSET + px - lw // 2
        # Clamp so label stays within spectrogram area
        spec_right = self._spec.mapToParent(self._spec.rect().topRight()).x()
        label_x = max(SIDE + CARD_INSET, min(label_x, spec_right - lw))
        label_y = (SIDE + CARD_INSET - self._cursor_label.height()) // 2
        self._cursor_label.move(label_x, max(0, label_y))
        self._cursor_label.show()
        self._filename_widget.hide()

    @safe_slot
    def _on_cursor_left(self) -> None:
        """Restore filename when cursor leaves spectrogram."""
        self._cursor_label.hide()
        self._filename_widget.show()

    @safe_slot
    def _on_quality_done(self, qa: Any) -> None:
        self._meta.load_analysis(qa)
        old_quality = self._quality_worker
        self._quality_worker = None
        self._hold_ref(old_quality)
        if qa and "upsampling" in qa:
            cutoff = qa["upsampling"].get("cutoff_hz")
            self._spec.set_cutoff_line(cutoff)

    def eventFilter(self, obj, event) -> bool:
        """状态栏铺到窗口底边，底边缩放要靠它转发（见 window_chrome.handle_frameless_press）。"""
        if obj is self.statusBar() and event.type() == QEvent.Type.MouseButtonPress:
            if handle_frameless_press(obj, event):
                return True
        return super().eventFilter(obj, event)

    def _flash_status(self, message: str, ms: int = 2500) -> None:
        """状态栏临时消息（toast-lite）：不动布局、不弹框，到期恢复文件信息。

        为什么不用 QMessageBox：保存 PNG / 批量完成这类"成功"反馈弹框会打断操作；
        失败才需要用户确认。
        """
        self._status_label.setText(message)
        if self._status_flash_timer is None:
            self._status_flash_timer = QTimer(self)
            self._status_flash_timer.setSingleShot(True)
            self._status_flash_timer.timeout.connect(self._restore_status)
        self._status_flash_timer.start(ms)

    def _restore_status(self) -> None:
        if self._current_path:
            info = self._analyzer.info() if self._analyzer else {}
            self._status_label.setText(" · ".join(
                str(v) for v in list(info.values())[:2] if v))
        else:
            self._status_label.setText(t("就绪", "Ready"))

    def _on_save_screenshot(self) -> None:
        if not self._spec:
            return
        default = str(self._current_path.with_suffix(".png").name) if self._current_path else "spectrogram.png"
        path_str, _ = QFileDialog.getSaveFileName(
            self, t("保存截图", "Save Screenshot"), default,
            "PNG Image (*.png)"
        )
        if path_str:
            img = self._spec.grabFramebuffer()
            if img:
                img.save(path_str, "PNG")
            self._flash_status(f"{t('已保存', 'Saved')}  {path_str}")

    def _start_batch_analysis(self, files: list[Path]) -> None:
        from spectra.frontend.batch_dialog import BatchProgressDialog
        from spectra.backend.batch import export_batch_csv

        dialog = BatchProgressDialog(len(files), self)
        dialog.show()

        self._batch_results = []
        worker = _BatchWorker(files)
        self._batch_worker = worker

        def on_progress(n, name, ok):
            dialog.update_progress(n, name, ok)

        def on_finished(results):
            self._batch_results = results
            # 此时 run() 刚 emit 完，线程可能还在跑 —— 先 _hold_ref 再置 None，
            # 否则 wrapper 被 GC → "QThread: Destroyed while thread is still running"
            if self._batch_worker is not None:
                self._hold_ref(self._batch_worker)
            self._batch_worker = None
            dialog.finish()
            self._status_label.setText(
                t(f"批量完成: {len(results)} 个文件",
                  f"Batch done: {len(results)} files"))

        def on_export():
            dest, _ = QFileDialog.getSaveFileName(
                self, t("导出CSV", "Export CSV"), "batch_analysis.csv",
                "CSV Files (*.csv)")
            if dest:
                export_batch_csv(self._batch_results, Path(dest))
                self._status_label.setText(f"{t('已导出', 'Exported')} {dest}")

        def on_cancel():
            if worker.isRunning():
                worker.requestInterruption()

        worker.progress.connect(on_progress)
        worker.results_ready.connect(on_finished)
        dialog.cancelled.connect(on_cancel)
        dialog._export_btn.clicked.connect(on_export)

        _start_worker(worker, self)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and self._is_audio(url.toLocalFile()):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        audio_paths = [Path(url.toLocalFile()) for url in event.mimeData().urls()
                       if url.isLocalFile() and self._is_audio(url.toLocalFile())]
        if len(audio_paths) == 1:
            self._load_file(audio_paths[0])
        elif len(audio_paths) > 1:
            self._start_batch_analysis(audio_paths)

    @safe_slot
    def _on_toggle_lang(self) -> None:
        toggle_lang()
        from spectra.lang import LANG
        self._lang_btn.setText("EN" if LANG == "zh" else "中")

    def _retranslate(self, _lang: str | None = None) -> None:
        self._update_tooltips()
        if self._logo_ok:
            pass  # logo 已替换品牌文字，不覆盖
        else:
            self._brand_label.setText("Spectra")
        self._open_btn.setText(t("打开文件", "Open File"))
        self._save_btn.setText(t("保存PNG", "Save PNG"))
        self._pal_label.setText(t("调色板", "Palette"))
        self._mode_label.setText(t("模式", "Mode"))
        self._yscale_label.setText(t("刻度", "Scale"))
        self._play_label.setText(t("播放", "Play"))
        self._zoom_hint.setText(
            t("滚轮: 缩放时间  Shift+滚轮: 缩放频率  双击: 重置",
              "Wheel: zoom time  Shift+Wheel: zoom freq  Dbl-click: reset"))
        self._empty_hint.setText(
            t("拖入音频文件，或按 Ctrl+O 打开",
              "Drop an audio file here, or press Ctrl+O"))
        if not self._current_path:
            self._status_label.setText(t("就绪", "Ready"))
        self._rebuild_output_menu(self._output_entries, self._current_output_channel())
        ch = self._current_output_channel()
        if self._output_btn is not None and ch is not None:
            self._output_btn.setText(ch.status_text(full=False, tr=self._tr))
            self._output_btn.setToolTip(ch.status_text(full=True, tr=self._tr))
        self._render_output_text()
        self.setWindowTitle("Spectra")

    def resizeEvent(self, event) -> None:
        """宽度变了就重算状态栏的输出通道文案（装不下就缩到只剩协议）。"""
        super().resizeEvent(event)
        self._render_output_text()

    def _on_minimize(self) -> None:
        self.showMinimized()

    def _on_maximize_toggle(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not getattr(self, "_rounded_applied", False):
            self._rounded_applied = True
            self._apply_win11_rounding()

    def _apply_win11_rounding(self) -> None:
        """Best-effort Win11 rounded corners for the frameless window (no-op elsewhere)."""
        try:
            import ctypes
            from ctypes import wintypes
            dwmapi = ctypes.windll.dwmapi  # Windows only
            DWMWA_WINDOW_CORNER_PREFERENCE = 33
            DWMWCP_ROUND = 2
            pref = ctypes.c_int(DWMWCP_ROUND)
            hwnd = int(self.winId())
            dwmapi.DwmSetWindowAttribute(
                wintypes.HWND(hwnd),
                DWMWA_WINDOW_CORNER_PREFERENCE,
                ctypes.byref(pref),
                ctypes.sizeof(pref),
            )
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        self._cancel_spectrum()
        self._cancel_quality()
        self._cancel_load()
        for worker in (self._preload_worker, self._probe_worker):
            _shutdown_worker(worker)
        if self._batch_worker is not None and self._batch_worker.isRunning():
            self._batch_worker.requestInterruption()
            self._batch_worker.wait(3000)
        super().closeEvent(event)

    @staticmethod
    def _is_audio(path: str) -> bool:
        return is_audio_file(path)
