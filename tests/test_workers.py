"""workers.py 的每个分支 —— 这是唯一能原生崩溃的模块，覆盖率必须最高。

不起线程：直接调 ``run()``，信号在同线程内是同步派发的，收集列表即可。
慢活（真实库加载、真实解码）用替身挡掉，测的是**分支逻辑**而不是依赖。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from spectra.frontend import workers


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication(sys.argv)


def _collect(signal):
    """连一个收集器，返回 list（同线程 emit 是同步的）。"""
    got: list[tuple] = []
    signal.connect(lambda *a: got.append(a))
    return got


def _db3():
    return (np.zeros(3), np.zeros(4), np.zeros((2, 4), dtype=np.float32))


class FakeAnalyzer:
    """只实现 worker 用到的那几个方法。"""

    duration = 2.0

    def __init__(self, *, cached=None, stream="ok", db=None, raises=None):
        self.calls: list[tuple] = []
        self._cached = cached
        self._stream = stream
        self._db = db if db is not None else _db3()
        self._raises = raises

    def cached_result(self, mode, n_fft):
        self.calls.append(("cached", mode, n_fft))
        return self._cached

    def spectrogram_db_streaming(self, **kw):
        self.calls.append(("stream", kw.get("n_fft")))
        if self._raises == "stream":
            raise RuntimeError("stream boom")
        if self._stream == "none":
            return None
        kw["on_init"](np.zeros(3), 5, 128)
        kw["on_block"](0, np.zeros((2, 3), dtype=np.float32))
        return (np.zeros(3), np.zeros(5), np.zeros((2, 5), dtype=np.float32))

    def spectrogram_db(self, **kw):
        self.calls.append(("db", kw.get("mode")))
        if self._raises == "db":
            raise RuntimeError("db boom")
        return self._db

    def analyze_quality(self, cancel_check=None):
        self.calls.append(("quality",))
        if self._raises == "quality":
            raise RuntimeError("quality boom")
        return {"peak_db": -1.0}


# ── _SpectrumWorker 的 5 个分支 ─────────────────────────────────────────

class TestSpectrumWorker:
    def test_cache_hit_skips_streaming(self):
        analyzer = FakeAnalyzer(cached=_db3())
        tw = workers._SpectrumWorker(analyzer, n_fft=2048, mode="standard")
        ready, fading = _collect(tw.result_ready), _collect(tw.fading)

        tw.run()

        assert len(ready) == 1 and ready[0][3] == "standard"
        assert len(fading) == 1
        assert ("stream", 2048) not in analyzer.calls

    def test_streaming_emits_init_block_done(self):
        analyzer = FakeAnalyzer(cached=None)
        tw = workers._SpectrumWorker(analyzer, n_fft=2048, mode="standard")
        init, block, done = _collect(tw.stream_init), _collect(tw.stream_block), _collect(tw.stream_done)
        ready = _collect(tw.result_ready)

        tw.run()

        assert len(init) == 1 and init[0][1] == 5 and init[0][2] == 2.0   # duration 而非 hop
        assert len(block) == 1 and block[0][0] == 0
        assert len(done) == 1
        assert ready == []                      # 流式路径不额外发 result_ready

    def test_short_file_falls_back_to_batch_path(self):
        analyzer = FakeAnalyzer(cached=None, stream="none")
        tw = workers._SpectrumWorker(analyzer, n_fft=2048, mode="standard")
        ready = _collect(tw.result_ready)

        tw.run()

        assert ("db", "standard") in analyzer.calls
        assert len(ready) == 1 and ready[0][3] == "standard"

    def test_cancel_emits_nothing_but_fading(self):
        analyzer = FakeAnalyzer(cached=None, stream="none")
        tw = workers._SpectrumWorker(analyzer, n_fft=2048, mode="standard")
        tw.isInterruptionRequested = lambda: True
        ready, fading = _collect(tw.result_ready), _collect(tw.fading)

        tw.run()

        assert ready == []
        assert ("db", "standard") not in analyzer.calls
        assert len(fading) == 1

    @pytest.mark.parametrize("mode", ["multi", "reassign"])
    def test_other_modes_go_straight_to_spectrogram_db(self, mode):
        analyzer = FakeAnalyzer()
        tw = workers._SpectrumWorker(analyzer, n_fft=4096, mode=mode)
        ready = _collect(tw.result_ready)

        tw.run()

        assert ("db", mode) in analyzer.calls
        assert ready[0][3] == mode

    @pytest.mark.parametrize("raises", ["stream", "db"])
    def test_failure_only_fades(self, raises):
        analyzer = FakeAnalyzer(cached=None, raises=raises)
        mode = "standard" if raises == "stream" else "multi"
        tw = workers._SpectrumWorker(analyzer, mode=mode)
        ready, fading = _collect(tw.result_ready), _collect(tw.fading)

        tw.run()

        assert ready == []
        assert len(fading) == 1                 # 浮层要收掉，否则界面卡在"加载中"


# ── 其余 worker ────────────────────────────────────────────────────────

class TestLoadWorker:
    def test_success_exposes_analyzer(self, monkeypatch):
        import spectra.backend.core as core

        class FakeAA:
            def __init__(self, path):
                self.filepath = path

        monkeypatch.setattr(core, "AudioAnalyzer", FakeAA)
        tw = workers._LoadWorker(Path("song.flac"))
        loaded, error = _collect(tw.loaded), _collect(tw.error)

        tw.run()

        assert len(loaded) == 1 and error == []
        assert isinstance(tw.analyzer, FakeAA)

    def test_failure_reports_message(self, monkeypatch):
        import spectra.backend.core as core

        def boom(_path):
            raise ValueError("坏文件")

        monkeypatch.setattr(core, "AudioAnalyzer", boom)
        tw = workers._LoadWorker(Path("bad.flac"))
        loaded, error = _collect(tw.loaded), _collect(tw.error)

        tw.run()

        assert loaded == []
        assert error and error[0][0] == "坏文件"
        assert tw.analyzer is None


class TestProbeWorker:
    def test_reports_capability(self):
        cap = object()

        class Engine:
            def capability(self, channel):
                return cap

        tw = workers._ProbeWorker(Engine(), channel="dev")
        ready = _collect(tw.ready)

        tw.run()

        assert ready == [(cap,)]

    def test_failure_reports_none(self):
        class Engine:
            def capability(self, channel):
                raise RuntimeError("device gone")

        tw = workers._ProbeWorker(Engine(), channel="dev")
        ready = _collect(tw.ready)

        tw.run()

        assert ready == [(None,)]


class TestQualityWorker:
    def test_reports_progress_and_result(self):
        analyzer = FakeAnalyzer()
        tw = workers._QualityWorker(analyzer)
        result, progress = _collect(tw.result_ready), _collect(tw.progress)

        tw.run()

        assert result == [({"peak_db": -1.0},)]
        assert [p[0] for p in progress] == [33, 90, 100]

    def test_failure_reports_none(self):
        tw = workers._QualityWorker(FakeAnalyzer(raises="quality"))
        result = _collect(tw.result_ready)

        tw.run()

        assert result == [(None,)]


class TestBatchWorker:
    def _patch(self, monkeypatch):
        import spectra.backend.batch as batch_mod
        import spectra.backend.core as core
        import spectra.backend.metadata as md_mod

        class FakeAA:
            def __init__(self, path):
                if "bad" in Path(path).name:
                    raise ValueError("cannot decode")
                self.path = path

            def analyze_quality(self):
                return {"peak_db": -1.0}

        monkeypatch.setattr(core, "AudioAnalyzer", FakeAA)
        monkeypatch.setattr(md_mod, "get_metadata", lambda p: {"title": Path(p).stem})
        monkeypatch.setattr(batch_mod, "flatten_analysis",
                            lambda md, qa, fp: {"filename": Path(fp).name, "title": md.get("title")})

    def test_mixed_success_and_failure(self, monkeypatch, tmp_path):
        self._patch(monkeypatch)
        files = [tmp_path / "a.flac", tmp_path / "bad.flac"]
        tw = workers._BatchWorker(files)
        results, progress = _collect(tw.results_ready), _collect(tw.progress)

        tw.run()

        rows = results[0][0]          # pyqtSignal(object) → 槽收到 (list,)
        assert rows[0]["title"] == "a"
        assert "error" in rows[1]
        assert progress == [(1, "a.flac", True), (2, "bad.flac", False)]

    def test_interruption_stops_before_any_file(self, monkeypatch, tmp_path):
        self._patch(monkeypatch)
        tw = workers._BatchWorker([tmp_path / "a.flac"])
        tw.isInterruptionRequested = lambda: True
        results = _collect(tw.results_ready)

        tw.run()

        assert results == [([],)]       # 一条结果都不算，但 results_ready 照样发


class TestPreloadWorker:
    def test_emits_ready_even_if_warmup_fails(self, monkeypatch):
        import spectra.backend.core as core

        monkeypatch.setattr(core, "_preload_dsp", lambda: (_ for _ in ()).throw(RuntimeError("warmup failed")))
        tw = workers._PreloadWorker()
        ready = _collect(tw.ready)

        tw.run()

        assert len(ready) == 1                   # 预热失败不能挡住启动


# ── 生命周期助手 ────────────────────────────────────────────────────────

class TestLifetimeHelpers:
    def test_start_worker_none_is_noop(self):
        assert workers._start_worker(None) is None

    def test_start_worker_accepts_sync_stand_in(self):
        started = []

        class StandIn:
            def start(self):
                started.append(True)

        out = workers._start_worker(StandIn())

        assert started == [True] and out is not None
        assert all(isinstance(w, workers.QThread) for w in workers._RUNNING_WORKERS)

    def test_release_worker_tolerates_unknown(self):
        workers._release_worker(object())        # 不在注册表里也不能抛

    def test_shutdown_worker_tolerates_sync_stand_in(self):
        workers._shutdown_worker(object())       # 没有 isRunning → 直接返回

    def test_safe_slot_swallows_exception(self):
        @workers.safe_slot
        def boom():
            raise RuntimeError("slot blew up")

        assert boom() is None

    def test_safe_slot_returns_value(self):
        @workers.safe_slot
        def ok(x):
            return x * 2

        assert ok(21) == 42
