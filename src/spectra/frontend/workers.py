"""QThread workers and their lifetime helpers.

Why a separate module: this is the only code that can crash the process
natively (a QThread wrapper garbage-collected while its thread still runs
means sip destructs a live QThread — no Python traceback). Keeping it out of
main_window.py lets tests exercise the lifetime rules without building a
window, and keeps the blast radius of a change here measurable.

Rules (see AGENTS.md):
  - every worker starts through ``_start_worker(worker, owner)``;
  - worker signals must not be named ``finished`` — that shadows
    ``QThread.finished`` and breaks the registry release.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import QThread, pyqtSignal

if TYPE_CHECKING:                       # 只用于注解，运行时不需要
    from spectra.backend.core import AudioAnalyzer
    from spectra.backend.output_devices import OutputChannel
    from spectra.frontend.playback_engine import PlaybackEngine

logger = logging.getLogger(__name__)


def safe_slot(fn):
    """Decorator: catch exceptions in Qt slots so they don't abort the process."""
    from functools import wraps
    @wraps(fn)
    def _wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            logger.exception("Unhandled in slot %s", fn.__qualname__)
    return _wrapper


# ── worker 生命周期 ────────────────────────────────────────────────
# QThread 的 wrapper 被 GC 时 sip 会直接 ~QThread —— 线程还在跑就析构是原生崩溃
# （access violation，不是 Python 异常）。测试/关窗时窗口对象说散就散，而 preload
# 里 librosa 的 import 要几秒，所以必须把 wrapper 钉到 thread 结束。
_RUNNING_WORKERS: list[QThread] = []


def _release_worker(worker: QThread) -> None:
    try:
        _RUNNING_WORKERS.remove(worker)
    except ValueError:
        pass


def _shutdown_worker(worker) -> None:
    """窗口析构时收尾：线程还在跑就中断并等它结束。

    注册表里的引用不在这里释放 —— 真正 finished 才释放，否则 wrapper 会在
    线程还在跑时被 GC，sip 直接 ~QThread → 原生崩溃。
    """
    try:
        is_running = getattr(worker, "isRunning", None)   # 测试里的同步替身没有这个方法
        if not callable(is_running) or not is_running():
            return
        worker.requestInterruption()
        worker.wait(2000)
    except (RuntimeError, ValueError):
        # RuntimeError = wrapper 已被 sip 析构（线程早就结束了），不用收尾
        pass


def _start_worker(worker: QThread, owner=None) -> QThread | None:
    """Start *worker*, keeping its wrapper alive until the thread finishes.

    `finished` 挂接在 start 之前：start 后 isRunning() 与 GC 之间有竞态，
    快 worker 可能已经结束 → 注册表里留一个永远不释放的引用。
    """
    if worker is None:
        return None
    # finished 是无参信号 —— 直接 connect(_release_worker) 会在 Qt 侧抛 TypeError，
    # 那个异常在事件循环里没人接 → 原生崩溃。测试里的同步替身没有 finished，兼容一下。
    finished = getattr(worker, "finished", None)
    if finished is not None:
        try:
            finished.connect(lambda w=worker: _release_worker(w))
        except (TypeError, RuntimeError):
            pass
    # 窗口先于 worker 死是常态（测试里尤其如此）：destroyed 时把线程收掉，
    # 不让它比窗口活得长 —— 否则 emit 到一个已析构的接收者就是 UB。
    destroyed = getattr(owner, "destroyed", None)
    if destroyed is not None:
        try:
            # destroyed 把被析构的 QObject 作为第一个参数传进来 —— 不接住它，
            # lambda 的默认参数 w 会被覆盖成窗口本身
            destroyed.connect(lambda _obj, w=worker: _shutdown_worker(w))
        except (TypeError, RuntimeError):
            pass
    if not isinstance(worker, QThread):
        # 测试里的同步替身（_SyncProbeWorker）没有线程可言，不入注册表
        worker.start()
        return worker
    _RUNNING_WORKERS.append(worker)
    worker.start()
    return worker


class _SpectrumWorker(QThread):
    stream_init  = pyqtSignal(object, int, float)         # freqs, total_cols, duration
    stream_block = pyqtSignal(int, object)                 # c0, block_db
    stream_done  = pyqtSignal(object, object, object)      # freqs, times, full_db
    # 注意：不要叫 finished —— 会遮蔽 QThread.finished（实测导致 _hold_ref 的
    # 回收 lambda 收错参数 → 僵尸 worker 永不释放，滞留整份解码音频）
    result_ready = pyqtSignal(object, object, object, str)  # freqs, times, db, mode
    fading       = pyqtSignal()

    def __init__(self, analyzer: AudioAnalyzer, n_fft: int = 2048,
                 mode: str = "multi") -> None:
        super().__init__()
        self._analyzer = analyzer
        self._n_fft = n_fft
        self._mode = mode

    def run(self) -> None:
        try:
            self._run_impl()
        except Exception:
            logger.exception("SpectrumWorker failed")
            self.fading.emit()

    def _run_impl(self) -> None:
        t0 = time.perf_counter()
        if self._mode == "standard":
            # ── Cache fast-path ──
            cached = self._analyzer.cached_result("standard", self._n_fft)
            if cached is not None:
                freqs, times, db = cached
                self.result_ready.emit(freqs, times, db, "standard")
                self.fading.emit()
                return
            # ── Streaming path ──
            def _init(freqs, total_cols, hop):
                self._freqs = freqs
                self._hop = hop
                self.stream_init.emit(freqs, total_cols, self._analyzer.duration)
            def _block(c0, blk):
                self.stream_block.emit(c0, blk)
            result = self._analyzer.spectrogram_db_streaming(
                n_fft=self._n_fft, block_cols=64,
                on_init=_init, on_block=_block,
                cancel_check=self.isInterruptionRequested)
            if result is not None:
                freqs, times, db = result
                self.stream_done.emit(freqs, times, db)
                logger.debug("STFT streaming (n_fft=%s, mode=%s): %.2fs",
                             self._n_fft, self._mode, time.perf_counter() - t0)
            elif not self.isInterruptionRequested():
                # File too short for streaming — fall back to non-streaming
                freqs, times, db = self._analyzer.spectrogram_db(
                    n_fft=self._n_fft, mode="standard")
                logger.debug("STFT fallback (n_fft=%s, mode=%s): %.2fs",
                             self._n_fft, "standard", time.perf_counter() - t0)
                self.result_ready.emit(freqs, times, db, "standard")
            # else: cancelled — emit nothing
        else:
            freqs, times, db = self._analyzer.spectrogram_db(
                n_fft=self._n_fft, mode=self._mode)
            logger.debug("STFT (n_fft=%s, mode=%s): %.2fs",
                         self._n_fft, self._mode, time.perf_counter() - t0)
            self.result_ready.emit(freqs, times, db, self._mode)
        self.fading.emit()


class _LoadWorker(QThread):
    """Load audio file + metadata in background — keeps UI responsive."""
    loaded = pyqtSignal()       # success — UI reads self.analyzer
    error  = pyqtSignal(str)    # failure

    def __init__(self, path: Path) -> None:
        super().__init__()
        self._path = path
        self.analyzer: AudioAnalyzer | None = None

    def run(self) -> None:
        try:
            from spectra.backend.core import AudioAnalyzer
            self.analyzer = AudioAnalyzer(self._path)
            self.loaded.emit()
        except Exception as e:
            self.error.emit(str(e))


class _PreloadWorker(QThread):
    """Background thread to warm up heavy libraries (librosa, pyfftw, scipy).
    Runs once at startup so the first file-open is instant."""
    ready = pyqtSignal()  # 不叫 finished：避免遮蔽 QThread.finished

    def run(self) -> None:
        try:
            from spectra.backend.core import _ensure_librosa
            _ensure_librosa()
            # Also warm up scipy (used by quality analysis)
            import scipy.signal  # noqa: F401
            import scipy.ndimage  # noqa: F401
        except Exception:
            pass
        self.ready.emit()


class _ProbeWorker(QThread):
    """启动时探测一次选中的输出通道。

    独占能力只能真开一次流才知道（PortAudio 不报能力），所以探测 = 开一次流再关掉。
    不在 GUI 线程跑：独占会静音其他应用，几十毫秒不能卡 UI。每个通道只探一次，
    结果缓存在引擎里。
    """
    ready = pyqtSignal(object)   # ChannelCapability

    def __init__(self, engine: PlaybackEngine, channel: OutputChannel) -> None:
        super().__init__()
        self._engine = engine
        self._channel = channel

    def run(self) -> None:
        try:
            self.ready.emit(self._engine.capability(self._channel))
        except Exception:
            logger.exception("输出通道探测失败")
            self.ready.emit(None)


class _QualityWorker(QThread):
    result_ready = pyqtSignal(object)  # 不叫 finished：避免遮蔽 QThread.finished
    progress = pyqtSignal(int)

    def __init__(self, analyzer: AudioAnalyzer) -> None:
        super().__init__()
        self._analyzer = analyzer

    def run(self) -> None:
        self.progress.emit(33)  # audio decoded
        try:
            result = self._analyzer.analyze_quality(
                cancel_check=self.isInterruptionRequested,
            )
        except Exception:
            logger.exception("QualityWorker failed")
            result = None
        self.progress.emit(90)  # STFT done
        self.result_ready.emit(result)
        self.progress.emit(100)  # render done


class _BatchWorker(QThread):
    results_ready = pyqtSignal(object)       # list[dict] — flattened results
    progress = pyqtSignal(int, str, bool)    # n, filename, ok

    def __init__(self, files: list[Path]) -> None:
        super().__init__()
        self._files = files

    def run(self) -> None:
        from spectra.backend.core import AudioAnalyzer as AA
        from spectra.backend.metadata import get_metadata
        from spectra.backend.batch import flatten_analysis

        results = []
        for i, fp in enumerate(self._files):
            if self.isInterruptionRequested():
                break
            try:
                analyzer = AA(fp)
                qa = analyzer.analyze_quality()
                md = get_metadata(fp)
                row = flatten_analysis(md, qa, fp)
                results.append(row)
                self.progress.emit(i + 1, fp.name, True)
            except Exception as e:
                results.append({"filename": fp.name, "filepath": str(fp), "error": str(e)})
                self.progress.emit(i + 1, fp.name, False)
        self.results_ready.emit(results)
