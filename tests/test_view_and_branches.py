"""只在"极值 / 边界"才走的分支 —— 用调小常量的方式逼出来，别造长素材。

覆盖三类：
1. 流式渲染的回退与取消（只有"文件太短""用户点了取消"才走）；
2. 分组降采样跨 block 的余数列（`_max_reduce_with_carry` 的 carry）；
3. 视图数学（滚轮锚点、边界钳制、光标读数）—— 纯函数，不需要 GL。

范式：TARGET_FRAMES / block_cols 这类常量在测试里现调，2 秒素材就能走到
"10 分钟素材才发生"的分支，比造大文件快两个数量级。
"""

from __future__ import annotations

import numpy as np
import pytest

from spectra.frontend import view_state


# ── 流式渲染：短文件回退 / 取消 ────────────────────────────────────────

def _analyzer(data: np.ndarray, sr: int = 8000):
    from spectra.backend.core import AudioAnalyzer
    a = AudioAnalyzer()
    a.filepath = None            # 关掉 STFT 缓存，测试之间不互相污染
    a.data = data if data.ndim > 1 else data[np.newaxis, :]
    a.sample_rate = sr
    a.duration = data.shape[-1] / sr
    a.channels = a.data.shape[0]
    return a


class TestStreamingBranches:
    def test_short_file_returns_none(self):
        """比 block_cols*2 还短就交给非流式路径 —— worker 靠 None 判断回退。"""
        sr = 8000
        a = _analyzer((0.1 * np.sin(2 * np.pi * 100 * np.arange(sr // 4) / sr)).astype(np.float32), sr)

        out = a.spectrogram_db_streaming(
            n_fft=256, block_cols=64,
            on_init=lambda *x: None, on_block=lambda *x: None)

        assert out is None

    def test_cancel_returns_none_and_stops_early(self):
        """取消要立刻返回 None，而不是把剩下的块算完。"""
        sr = 8000
        a = _analyzer((0.1 * np.sin(2 * np.pi * 100 * np.arange(sr) / sr)).astype(np.float32), sr)
        blocks = []

        out = a.spectrogram_db_streaming(
            n_fft=256, block_cols=8,
            on_init=lambda *x: None,
            on_block=lambda c0, blk: blocks.append(c0),
            cancel_check=lambda: True)

        assert out is None
        assert blocks == []

    def test_streaming_result_matches_columns(self):
        """整段跑完：列数 = on_init 报的 total_cols，时间轴严格递增。"""
        sr = 8000
        a = _analyzer((0.1 * np.sin(2 * np.pi * 100 * np.arange(sr) / sr)).astype(np.float32), sr)
        seen = {}

        freqs, times, db = a.spectrogram_db_streaming(
            n_fft=256, block_cols=8,
            on_init=lambda f, total, hop: seen.update(total=total),
            on_block=lambda c0, blk: None,
            cancel_check=lambda: False)

        assert db.shape == (len(freqs), seen["total"])
        assert np.all(np.diff(times) > 0)


# ── 分组降采样：跨 block 的余数列 ──────────────────────────────────────

class TestMaxReduceWithCarry:
    """流式渲染靠它把原始列压成 target 列；余数列必须带到下一个 block。"""

    def test_groups_of_three_keep_group_max(self):
        from spectra.backend._state import _max_reduce_with_carry
        block = np.array([[1.0, 5.0, 3.0, 2.0, 2.0, 9.0]], dtype=np.float32)

        reduced, carry = _max_reduce_with_carry(block, 3, None)

        assert reduced.tolist() == [[5.0, 9.0]]     # 两组各自取 max
        assert carry is None

    def test_carry_joins_next_block(self):
        from spectra.backend._state import _max_reduce_with_carry
        carry = np.array([[2.0, 2.0]], dtype=np.float32)
        block = np.array([[7.0, 1.0]], dtype=np.float32)

        reduced, carry2 = _max_reduce_with_carry(block, 3, carry)

        assert reduced.tolist() == [[7.0]]                  # max(2, 2, 7)
        assert carry2.tolist() == [[1.0]]                   # 余下 1 列继续带

    def test_no_full_group_returns_everything_as_carry(self):
        from spectra.backend._state import _max_reduce_with_carry
        block = np.array([[1.0, 2.0]], dtype=np.float32)

        reduced, carry = _max_reduce_with_carry(block, 4, None)

        assert reduced.shape == (1, 0)
        assert carry.tolist() == [[1.0, 2.0]]

    def test_factor_one_is_identity(self):
        from spectra.backend._state import _max_reduce_with_carry
        block = np.arange(6, dtype=np.float32).reshape(1, 6)

        reduced, carry = _max_reduce_with_carry(block, 1, None)

        assert np.array_equal(reduced, block)
        assert carry is None


# ── 视图数学（滚轮缩放 / 光标读数） ────────────────────────────────────

class TestViewZoom:
    def test_factor_matches_fifteen_percent_per_notch(self):
        assert view_state.wheel_steps_to_factor(120) == pytest.approx(0.85)
        assert view_state.wheel_steps_to_factor(-120) == pytest.approx(1 / 0.85)
        assert view_state.wheel_steps_to_factor(0) == 1.0

    def test_anchor_stays_under_the_cursor(self):
        """缩放锚点不变 —— 否则滚轮下图像会从光标底下跑掉。"""
        t0, t1, fx = 0.2, 0.6, 0.25
        anchor_before = t0 + fx * (t1 - t0)

        n0, n1 = view_state.zoom_range(t0, t1, 0.85, fx, view_state.MIN_T_RANGE)

        assert n0 + fx * (n1 - n0) == pytest.approx(anchor_before)

    def test_zoom_in_shrinks_and_zoom_out_grows(self):
        n0, n1 = view_state.zoom_range(0.2, 0.6, 0.85, 0.5, view_state.MIN_T_RANGE)
        assert n1 - n0 == pytest.approx(0.4 * 0.85)
        m0, m1 = view_state.zoom_range(0.2, 0.6, 1 / 0.85, 0.5, view_state.MIN_T_RANGE)
        assert m1 - m0 > n1 - n0

    def test_zoom_stays_inside_unit_window(self):
        for anchor in (0.0, 0.5, 1.0):
            for factor in (0.5, 0.85, 1.2, 4.0):
                v0, v1 = view_state.zoom_range(0.0, 1.0, factor, anchor, view_state.MIN_T_RANGE)
                assert 0.0 <= v0 < v1 <= 1.0, (anchor, factor, v0, v1)

    def test_zoom_never_exceeds_full_range(self):
        v0, v1 = view_state.zoom_range(0.1, 0.2, 100.0, 0.5, view_state.MIN_T_RANGE)
        assert (v0, v1) == (0.0, 1.0)

    def test_minimum_span_is_enforced(self):
        v0, v1 = view_state.zoom_range(0.5, 0.5 + 1e-6, 0.5, 0.5, view_state.MIN_T_RANGE)
        assert v1 - v0 == pytest.approx(view_state.MIN_T_RANGE)

    def test_clamp_view_fixes_out_of_bounds(self):
        assert view_state.clamp_view(-0.2, 1.3, -1.0, 2.0) == (0.0, 1.0, 0.0, 1.0)

    def test_clamp_view_recentres_zero_width_span(self):
        t0, t1, f0, f1 = view_state.clamp_view(0.5, 0.5, 0.3, 0.3)
        assert t1 - t0 == pytest.approx(view_state.MIN_T_RANGE)
        assert f1 - f0 == pytest.approx(view_state.MIN_F_RANGE)


class TestViewMapping:
    sr = 48000
    freqs = np.linspace(0, 24000, 4097)

    def test_time_round_trip(self):
        for secs in (0.0, 3.3, 59.9):
            px = view_state.time_to_px(secs, 1000, 60.0, 0.0, 1.0)
            assert view_state.px_to_time(px, 1000, 60.0, 0.0, 1.0) == pytest.approx(secs, abs=0.06)

    def test_time_mapping_honours_view_window(self):
        # 只看后半段：左边缘 = 30 s，右边缘 = 60 s
        assert view_state.px_to_time(0, 1000, 60.0, 0.5, 1.0) == pytest.approx(30.0)
        assert view_state.px_to_time(1000, 1000, 60.0, 0.5, 1.0) == pytest.approx(60.0)

    def test_time_to_px_zero_duration(self):
        assert view_state.time_to_px(1.0, 100, 0.0, 0.0, 1.0) == 0

    def test_freq_mapping_endpoints_all_modes(self):
        for mode in ("linear", "log", "mel", "bark"):
            top = view_state.pixel_to_freq(0, 500, 0.0, 1.0, 20.0, 20000.0, mode, self.freqs)
            bottom = view_state.pixel_to_freq(500, 500, 0.0, 1.0, 20.0, 20000.0, mode, self.freqs)
            assert top == pytest.approx(20000.0, rel=1e-3), mode
            assert bottom == pytest.approx(20.0, rel=1e-6), mode

    def test_freq_mapping_is_monotonic(self):
        for mode in ("linear", "log", "mel", "bark"):
            ys = [view_state.pixel_to_freq(y, 500, 0.0, 1.0, 20.0, 20000.0, mode, self.freqs)
                  for y in range(0, 501, 25)]
            assert all(b <= a for a, b in zip(ys, ys[1:])), mode

    def test_freq_view_window_widens_bottom(self):
        # log 模式下 view 分数是「对数区间的分数」：顶部 = 20·(20000/20)^0.3 ≈ 159 Hz
        top = view_state.pixel_to_freq(0, 500, 0.0, 0.3, 20.0, 20000.0, "log", self.freqs)
        assert top == pytest.approx(20.0 * (20000.0 / 20.0) ** 0.3, rel=1e-6)

    def test_freq_mapping_without_data(self):
        assert view_state.pixel_to_freq(10, 500, 0.0, 1.0, 20.0, 20000.0, "mel", None) == 0.0


class TestSampleDb:
    def test_reads_nearest_cell(self):
        matrix = np.arange(12, dtype=np.float32).reshape(3, 4)
        freqs = np.array([0.0, 1000.0, 2000.0])

        assert view_state.sample_db(matrix, freqs, 4.0, 0.0, 0.0) == 0.0
        # 时间按 duration 归一到帧索引，落在最后一帧要正好等于 duration
        assert view_state.sample_db(matrix, freqs, 4.0, 4.0, 2000.0) == pytest.approx(11.0)

    def test_clamps_out_of_range(self):
        matrix = np.arange(12, dtype=np.float32).reshape(3, 4)
        freqs = np.array([0.0, 1000.0, 2000.0])

        assert view_state.sample_db(matrix, freqs, 4.0, -5.0, -100.0) == 0.0
        assert view_state.sample_db(matrix, freqs, 4.0, 99.0, 99999.0) == pytest.approx(11.0)

    def test_empty_matrix_returns_floor(self):
        assert view_state.sample_db(None, None, 1.0, 0.0, 100.0) == -120.0
        assert view_state.sample_db(np.zeros((0, 0), dtype=np.float32), None, 1.0, 0.0, 100.0) == -120.0


# ── 时间轴降采样：两条路径同一口径 ─────────────────────────────────────

class TestDownsampleColumns:
    """分组口径以前有两份实现（批量 floor+尾组 / 流式 floor+1），因子不同 →
    同一文件在两条路径上时间分辨率不同。现在共用 downsample_factor。"""

    def test_factor_is_one_below_target(self):
        from spectra.backend._state import downsample_factor
        assert downsample_factor(100, 128) == 1
        assert downsample_factor(128, 128) == 1

    def test_slightly_over_target_keeps_full_resolution(self):
        """target+1 列这种"只是略微超"的情形不分组 —— 否则白砍一半分辨率。"""
        from spectra.backend._state import downsample_factor
        assert downsample_factor(129, 128) == 1
        assert downsample_factor(173, 128) == 1
        assert downsample_factor(256, 128) == 1

    def test_groups_only_past_twice_the_target(self):
        """超过 2×target 才分组，且 ceil 保证不丢尾组。"""
        from spectra.backend._state import downsample_factor
        assert downsample_factor(257, 128) == 3      # ceil(257/128)
        assert downsample_factor(5 * 128, 128) == 5
        assert downsample_factor(129 * 10, 128) == 11

    def test_identity_when_under_target(self):
        from spectra.backend._state import downsample_columns
        db = np.arange(12, dtype=np.float32).reshape(2, 6)
        times = np.arange(6, dtype=np.float64)

        out_db, out_times = downsample_columns(db, times, 128)

        assert out_db is db and out_times is times

    def test_group_max_and_mean_time(self):
        from spectra.backend._state import downsample_columns
        db = np.array([[1.0, 5.0, 3.0, 2.0, 7.0, 0.0]], dtype=np.float32)
        times = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

        out_db, out_times = downsample_columns(db, times, 2)   # 6 > 2*2 → factor=3

        assert out_db.tolist() == [[5.0, 7.0]]
        assert out_times.tolist() == [1.0, 4.0]

    def test_tail_group_is_kept(self):
        """尾组不足一组也要单独成列 —— 丢尾巴就是丢最后一段声音。"""
        from spectra.backend._state import downsample_columns
        db = np.array([[1.0, 2.0, 3.0, 4.0, 9.0]], dtype=np.float32)
        times = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

        out_db, out_times = downsample_columns(db, times, 2)   # 5 > 2*2 → factor=ceil(5/2)=3

        assert out_db.tolist() == [[3.0, 9.0]]          # [1,2,3]→3，[4,9]→9（尾组）
        assert out_times.tolist() == [1.0, 3.5]

    def test_output_column_count_matches_factor(self):
        from spectra.backend._state import downsample_columns, downsample_factor
        for raw in (5, 7, 16, 17, 100, 173):
            db = np.zeros((3, raw), dtype=np.float32)
            times = np.arange(raw, dtype=np.float64)
            target = 8
            factor = downsample_factor(raw, target)
            out_db, out_times = downsample_columns(db, times, target)
            assert out_db.shape[1] == -(-raw // factor)
            assert len(out_times) == out_db.shape[1]


# ── FFTW wisdom 落盘（只在进程退出时跑，之前完全没测） ────────────────

class TestWisdomFlush:
    def test_no_write_when_not_dirty(self, tmp_path, monkeypatch):
        from spectra.backend import _state
        target = tmp_path / "wisdom.pkl"
        monkeypatch.setattr(_state, "_wisdom_path", str(target))
        monkeypatch.setattr(_state, "_wisdom_dirty", False)

        _state._flush_wisdom()

        assert not target.exists()

    def test_writes_and_clears_dirty_flag(self, tmp_path, monkeypatch):
        pytest.importorskip("pyfftw")
        from spectra.backend import _state
        target = tmp_path / "wisdom.pkl"
        monkeypatch.setattr(_state, "_wisdom_path", str(target))
        monkeypatch.setattr(_state, "_wisdom_dirty", True)

        _state._flush_wisdom()

        assert target.exists() and target.stat().st_size > 0
        assert _state._wisdom_dirty is False

    def test_survives_unwritable_path(self, tmp_path, monkeypatch):
        """wisdom 写不下去只是变慢，不能让 atexit 抛异常。"""
        from spectra.backend import _state
        monkeypatch.setattr(_state, "_wisdom_path", str(tmp_path / "no_dir" / "w.pkl"))
        monkeypatch.setattr(_state, "_wisdom_dirty", True)

        _state._flush_wisdom()          # 目录不存在 → 内部吞掉异常

        assert _state._wisdom_dirty is False
