"""Spectrum analysis mixin — STFT, multi-resolution, reassigned, mel, MFCC."""

from __future__ import annotations

import numpy as np

from ._state import (
    _stft_cache,
    _stft_lock,
    _MAX_STFT_CACHE,
    _ensure_wisdom,
    _max_reduce_with_carry,
    downsample_columns,
    downsample_factor,
)


_TINY = 1e-12

# 相位重分配按帧分块。实测（4 分钟 / 44.1k，i5-7200U）：整段 9.5s / +2.05GB，
# 分块 2048 帧 10.3s / +0.67GB。块大小不影响结果（每帧独立，测试钉了逐位相同），
# 只影响峰值内存与 librosa.stft 的调用次数。
_REASSIGN_BLOCK_FRAMES = 2048


def _amp_scale(win: np.ndarray, n_fft: int, n_freqs: int) -> np.ndarray:
    """每 bin 的单边谱幅度归一化因子（把 STFT 幅度还原成相对满量程的幅度）。

    单边谱 ×2，再除以窗相干增益 mean(w)。DC 与 Nyquist bin 不加倍。
    hann 窗 mean = 0.5 → 因子 = 4/n_fft（比旧的 mag/n_fft 高 6.02 dB）。
    """
    cg = float(np.mean(win)) if len(win) else 1.0
    if cg <= 1e-12:
        cg = 1.0
    base = 2.0 / (n_fft * cg)
    scale = np.full(n_freqs, base, dtype=np.float32)
    scale[0] = base / 2.0
    if n_freqs > 1 and n_fft % 2 == 0:
        scale[-1] = base / 2.0
    return scale


def _to_db(mag: np.ndarray, scale: np.ndarray, ref: str = "dbfs") -> np.ndarray:
    """幅度 → dB。ref='dbfs'（默认，真 dBFS）或 ref='peak'（峰值归一化显示）。

    全程原地运算：长文件的 dB 矩阵是 4097×16384 量级（268 MB），走
    ``a / r → maximum → log10 → *20`` 的临时数组链会一次性多占 1 GB 以上。
    """
    s = np.asarray(scale, dtype=np.float32)
    if mag.ndim > 1:
        s = s.reshape((-1,) + (1,) * (mag.ndim - 1))
    a = np.multiply(mag, s, dtype=np.float32)      # 新数组，不动入参
    if ref == "peak":
        r = float(np.max(a)) if a.size else 0.0
        if r <= 1e-12:
            r = 1.0
        if r != 1.0:
            a /= r
    np.maximum(a, _TINY, out=a)
    np.log10(a, out=a)
    a *= 20.0
    return a


class _SpectrumMixin:
    """Mixed into AudioAnalyzer.  Expects self.data, self.sample_rate, etc."""

    TARGET_FRAMES = 16384

    # ------------------------------------------------------------------
    # Cache key / hop
    # ------------------------------------------------------------------
    def _resolve_hop(self, n_fft: int, hop_length: int | None) -> int:
        if hop_length is not None:
            return int(hop_length)
        if self.duration > 0:
            target_hop = int(self.duration * self.sample_rate / self.TARGET_FRAMES)
            return max(n_fft // 8, min(n_fft, target_hop))
        return n_fft // 4

    def _cache_key(self, mode: str, n_fft: int, hop: int, window: str, ref: str):
        """规范化缓存键 — 两条路径共用同一形状。含文件指纹，防止文件被改后读到旧结果。"""
        if not self.filepath:
            return None
        try:
            st = self.filepath.stat()
            fingerprint = (int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            fingerprint = (0, 0)
        return (str(self.filepath), fingerprint, mode, int(n_fft), int(hop), window, ref)

    def cached_result(self, mode: str, n_fft: int, window: str = "hann",
                      ref: str = "dbfs", hop: int | None = None):
        """UI 缓存快路径：用同一个规范化键查缓存。

        调用方自己拼键永远跟不上（hop 是文件长度决定的），所以由这里统一算。
        """
        key = self._cache_key(mode, n_fft, self._resolve_hop(n_fft, hop), window, ref)
        if key is None:
            return None
        with _stft_lock:
            return _stft_cache.get(key)

    def invalidate_cache(self, mode: str | None = None, n_fft: int | None = None) -> int:
        """Drop cached STFT results matching mode/n_fft. Returns number removed."""
        removed = 0
        with _stft_lock:
            for key in list(_stft_cache.keys()):
                if (mode is None or key[2] == mode) and (n_fft is None or key[3] == int(n_fft)):
                    _stft_cache.pop(key, None)
                    removed += 1
        return removed

    # ------------------------------------------------------------------
    # STFT
    # ------------------------------------------------------------------
    def stft(
        self,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import librosa
        if self.data is None:
            raise RuntimeError("未加载音频")
        hop = hop_length or (n_fft // 4)
        if win_length is None:
            win_length = n_fft
        audio = self.waveform
        S = librosa.stft(audio, n_fft=n_fft, hop_length=hop,
                         win_length=win_length, window=window)
        freqs = librosa.fft_frequencies(sr=self.sample_rate, n_fft=n_fft)
        times = librosa.frames_to_time(
            np.arange(S.shape[1]), sr=self.sample_rate, hop_length=hop)
        return freqs, times, S

    # ------------------------------------------------------------------
    # Spectrogram (dB)
    # ------------------------------------------------------------------
    def spectrogram_db(
        self,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
        mode: str = "standard",
        ref: str = "dbfs",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute dB spectrogram.

        Parameters
        ----------
        mode : str
            "standard" — single fixed-size STFT (default).
            "multi"    — multi-resolution: large FFT at lows, small at highs.
            "reassign" — phase-reassigned spectrogram for sharper harmonics.
        ref : str
            "dbfs" (default) — absolute reference, values are true dBFS.
            "peak" — normalise to the file's own maximum (display option).
        """
        import librosa
        _ensure_wisdom()
        hop = self._resolve_hop(n_fft, hop_length)
        cache_key = self._cache_key(mode, n_fft, hop, window, ref)
        if cache_key:
            with _stft_lock:
                if cache_key in _stft_cache:
                    return _stft_cache[cache_key]

        win = np.asarray(librosa.filters.get_window(window, win_length or n_fft), dtype=np.float32)
        if len(win) < n_fft:
            win = np.pad(win, (0, n_fft - len(win)))
        scale = _amp_scale(win, n_fft, n_fft // 2 + 1)

        if mode == "multi":
            result = self._multi_resolution_stft(window, ref)
        elif mode == "reassign":
            result = self._reassigned_spectrogram(n_fft, hop, win_length, window, ref)
        else:
            freqs, times, S = self.stft(n_fft, hop, win_length, window)
            result = (freqs, times, _to_db(np.abs(S), scale, ref))

        # ── Downsample the time axis (only if the hop overshot the target) ──
        freqs, times, db = result
        if db.shape[1] > self.TARGET_FRAMES:
            db, times = downsample_columns(db, times, self.TARGET_FRAMES)
            result = (freqs, times, db)

        if cache_key:
            with _stft_lock:
                _stft_cache[cache_key] = result
                while len(_stft_cache) > _MAX_STFT_CACHE:
                    _stft_cache.popitem(last=False)

        from . import _state
        _state._wisdom_dirty = True

        return result

    # ------------------------------------------------------------------
    # Streaming Spectrogram (Spek-style scroll render)
    # ------------------------------------------------------------------
    def spectrogram_db_streaming(
        self, *,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
        block_cols: int = 64,
        on_init,
        on_block,
        cancel_check=lambda: False,
    ):
        """Compute dB spectrogram in a streaming fashion.

        Returns ``(freqs, times, full_db)`` on success, ``None`` if cancelled
        or if the file is too short for meaningful streaming.

        Uses absolute dBFS reference (ref = 1.0) rather than per-file peak
        normalisation, because the global maximum is not known ahead of time.
        The shader's vmin/vmax range (-120..0 dB) absorbs the offset.
        """
        _ensure_wisdom()
        from scipy.signal import get_window

        import pyfftw

        audio = self.waveform
        sr = self.sample_rate
        n_fft_w = win_length or n_fft
        n_freqs = n_fft // 2 + 1

        # ── Hop calculation (same as spectrogram_db) ──
        hop = self._resolve_hop(n_fft, hop_length)

        pad = n_fft // 2
        audio_padded = np.pad(audio.astype(np.float32), pad, mode='reflect')
        N_pad = len(audio_padded)

        raw_cols = 1 + (N_pad - n_fft) // hop

        # ── Short file: signal caller to use non-streaming path ──
        if raw_cols < block_cols * 2:
            return None

        # ── Downsample factor (keep output cols ≤ TARGET_FRAMES) ──
        downsample = downsample_factor(raw_cols, self.TARGET_FRAMES)
        total_cols = -(-raw_cols // downsample)

        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr).astype(np.float64)

        # ── Window (pre-compute, shared across all blocks) ──
        win = get_window(window, n_fft_w).astype(np.float32)
        if n_fft_w < n_fft:
            win = np.pad(win, (0, n_fft - n_fft_w))
        scale = _amp_scale(win, n_fft, n_freqs)

        on_init(freqs, total_cols, hop)

        # ── FFTW batch plan ──
        buf_time = pyfftw.empty_aligned((n_fft, block_cols), dtype='float32')
        buf_freq = pyfftw.empty_aligned((n_freqs, block_cols), dtype='complex64')
        _fft_threads = max(1, min(4, pyfftw.config.NUM_THREADS // 2))
        fft = pyfftw.FFTW(buf_time, buf_freq, axes=(0,), direction='FFTW_FORWARD',
                          flags=('FFTW_MEASURE',), threads=_fft_threads)

        # ── Streaming loop ──
        acc = np.zeros((n_freqs, total_cols), dtype=np.float32)
        carry = None
        out_col = 0

        for c0 in range(0, raw_cols, block_cols):
            if cancel_check():
                return None

            cnt = min(block_cols, raw_cols - c0)
            offset = c0 * hop

            # Vectorized frame extraction via stride tricks (replaces per-column loop)
            # shape=(n_fft, cnt): rows are samples within a frame, columns are frames
            # stride[0]=1 element (adjacent samples), stride[1]=hop elements (next frame start)
            strides = (audio_padded.strides[0], audio_padded.strides[0] * hop)
            frames = np.lib.stride_tricks.as_strided(
                audio_padded[offset:], shape=(n_fft, cnt), strides=strides)
            buf_time[:, :cnt] = frames * win[:, None]
            if cnt < block_cols:
                buf_time[:, cnt:] = 0.0

            fft()

            mag = np.abs(buf_freq[:, :cnt])
            block_db = _to_db(mag, scale)

            if downsample > 1:
                block_db, carry = _max_reduce_with_carry(block_db, downsample, carry)

            bw = block_db.shape[1]
            if bw > 0:
                acc[:, out_col:out_col + bw] = block_db
                on_block(out_col, block_db)
                out_col += bw

        # Flush remaining carry: 部分组要取整组的 max，不能只取第一列
        if carry is not None and out_col < total_cols:
            carry_col = carry.max(axis=1, keepdims=True).astype(np.float32)
            acc[:, out_col] = carry_col[:, 0]
            on_block(out_col, carry_col)
            out_col += 1

        acc = acc[:, :out_col]

        if downsample > 1:
            # 每个输出列对应全局列序列的连续一组；取组中心而不是组起点
            g_full = raw_cols // downsample
            rem = raw_cols - g_full * downsample
            centers = np.arange(out_col, dtype=np.float64)
            full = min(g_full, out_col)
            centers[:full] = np.arange(full) * downsample + (downsample - 1) / 2.0
            if full < out_col:
                centers[full] = full * downsample + (rem - 1) / 2.0
            times = (centers * hop / sr).astype(np.float64)
        else:
            times = (np.arange(out_col) * hop / sr).astype(np.float64)

        # Write back to cache so second load is instant
        if self.filepath:
            with _stft_lock:
                _stft_cache[self._cache_key("standard", n_fft, hop, window, "dbfs")] = (freqs, times, acc)
                while len(_stft_cache) > _MAX_STFT_CACHE:
                    _stft_cache.popitem(last=False)

        from . import _state
        _state._wisdom_dirty = True

        return freqs, times, acc

    # ------------------------------------------------------------------
    # Multi-Resolution STFT
    # ------------------------------------------------------------------
    def _multi_resolution_stft(
        self,
        window: str = "hann",
        ref: str = "dbfs",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Three-band multi-resolution STFT on a uniform row grid.

        Bands: low 0–320 Hz (n_fft 8192), mid 320–2800 Hz (2048), high 2800 Hz–Nyquist (512).
        Each band's rows are placed on the finest band's grid (spacing sr/8192 ≈ 5.86 Hz
        at 48 kHz) by nearest-row mapping; rows covered by two bands (the crossfade
        regions) take the max across bands.

        Why a grid instead of concatenated band rows: the concatenated version jumped
        backwards at band boundaries (`freqs` non-monotonic at rows 54 and 178 on a
        48 kHz file), so the Y axis and the cursor reported the wrong frequency for
        those rows; a plain grid keeps freqs strictly monotonic and needs no per-row
        LUT in the shader.

        Hop: 512 for short files, widened (`ceil(n / TARGET_FRAMES)`) once one fixed-hop
        pass would exceed TARGET_FRAMES columns — a 10-minute track at hop 512 is
        4097 × 51700 floats (847 MB) and OOMed on 8 GB machines.

        Memory: each band streams through the signal in 512-column blocks with
        ``center=False`` on a pre-padded signal (the slice start is shifted by
        ``pad - n_fft//2`` so every column keeps the window centre it would have had
        under ``center=True``), folding into ``acc`` with a running max. Only the
        (n_rows, n_cols) accumulator scales with track length.
        """
        import librosa
        audio = self.waveform.astype(np.float32, copy=False)
        sr = self.sample_rate
        nyq = sr / 2.0
        grid_n = 8192
        bands = ((8192, 0.0, 320.0), (2048, 320.0, 2800.0), (512, 2800.0, nyq))

        n_samples = len(audio)
        hop = max(512, -(-n_samples // self.TARGET_FRAMES))
        n_cols = 1 + n_samples // hop

        pad = grid_n // 2
        mode = "reflect" if n_samples > pad else "constant"
        padded = np.pad(audio, pad, mode=mode)

        grid = librosa.fft_frequencies(sr=sr, n_fft=grid_n)
        acc = np.zeros((len(grid), n_cols), dtype=np.float32)
        filled = False
        block_cols = 512

        for n_fft, f_lo, f_hi in bands:
            f_hi = min(f_hi, nyq)
            win = np.asarray(librosa.filters.get_window(window, n_fft), dtype=np.float32)
            scale = _amp_scale(win, n_fft, n_fft // 2 + 1).reshape(-1, 1)
            bf = np.fft.rfftfreq(n_fft, 1.0 / sr)
            mask = (bf >= f_lo) & (bf <= f_hi)
            if not np.any(mask):
                continue
            band_f = bf[mask]
            # 每个 grid 行取本频段内最近的行（重叠区跨频段取 max）
            idx = np.clip(np.searchsorted(band_f, grid), 0, len(band_f) - 1)
            lo = np.clip(idx - 1, 0, len(band_f) - 1)
            nearest = np.where(np.abs(band_f[lo] - grid) < np.abs(band_f[idx] - grid), lo, idx)
            rows = np.nonzero((grid >= f_lo) & (grid <= f_hi))[0]
            r0, r1 = int(rows[0]), int(rows[-1]) + 1
            row_map = nearest[r0:r1]                      # 网格行 → 频段内行号
            band_scale = scale[mask]

            for c0 in range(0, n_cols, block_cols):
                c1 = min(c0 + block_cols, n_cols)
                start = c0 * hop + pad - n_fft // 2
                seg = padded[start: start + (c1 - c0 - 1) * hop + n_fft]
                S = librosa.stft(seg, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                                 window=win, center=False)
                mapped = (np.abs(S[mask]) * band_scale)[row_map]
                np.maximum(acc[r0:r1, c0:c1], mapped, out=acc[r0:r1, c0:c1])
            filled = True

        if not filled:
            raise RuntimeError("Multi-resolution STFT produced no bands")
        db = _to_db(acc, 1.0, ref)                     # 已是 float32
        times = (np.arange(n_cols) * hop / sr).astype(np.float64)
        return grid.astype(np.float64), times, db

    # ------------------------------------------------------------------
    # Reassigned Spectrogram (iZotope RX style)
    # ------------------------------------------------------------------
    def _reassigned_spectrogram(
        self,
        n_fft: int = 4096,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
        ref: str = "dbfs",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Auger–Flandrin phase reassignment (IEEE TASSP 1995).

        Energy in each window slot is moved to (instantaneous frequency, group delay)
        instead of staying at the bin centre:

            f̂(k,j) = f_k − Im(D/X) · sr / 2π       D = STFT with window g'(m)
            t̂(k,j) = j·hop/sr + Re(C/X) / sr       C = STFT with window m·g(m)

        Sign and scaling were checked against ground truth: a linear chirp (instantaneous
        frequency known analytically — matched within 1 Hz) and a single-sample click at a
        known time (reassigned onto that time). Empty cells keep 0 amplitude.

        Memory: each slot is reassigned independently, so the STFTs are computed in
        blocks of ``_REASSIGN_BLOCK_FRAMES`` columns and only the (n_freqs × n_frames)
        accumulators are kept. Whole-signal buffering held three complex STFTs plus a
        dozen float64 temporaries at once — 2 GB for a 4-minute track.
        """
        import librosa
        audio = self.waveform
        sr = self.sample_rate
        hop = self._resolve_hop(n_fft, hop_length)
        wlen = win_length or n_fft

        win = np.asarray(librosa.filters.get_window(window, wlen), dtype=np.float64)
        if len(win) < n_fft:
            win = np.pad(win, (0, n_fft - len(win)))
        gprime = np.gradient(win)                      # 窗导数
        ramp = np.arange(n_fft) - wlen / 2.0           # 窗内局部时间（相对窗中心）

        win_ramp = win * ramp
        n_freqs = n_fft // 2 + 1
        freqs_base = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        n_samples = len(audio)
        n_frames = 1 + n_samples // hop                # 与 librosa 的 center=True 同口径

        # 预 pad 一次，块内用 center=False 切片；起点偏移 pad - n_fft//2，让每一列
        # 保持它在 center=True 下应有的窗中心（与多分辨率那条路径同一套做法）。
        pad = n_fft // 2
        mode = "reflect" if n_samples > pad else "constant"
        padded = np.pad(audio, pad, mode=mode)

        acc = np.zeros((n_freqs, n_frames), dtype=np.float64)
        cnt = np.zeros((n_freqs, n_frames), dtype=np.int64)
        eps = np.finfo(np.float64).eps
        t_max = (n_frames - 1) * hop / sr

        for c0 in range(0, n_frames, _REASSIGN_BLOCK_FRAMES):
            c1 = min(c0 + _REASSIGN_BLOCK_FRAMES, n_frames)
            start = c0 * hop + pad - n_fft // 2
            seg = padded[start: start + (c1 - c0 - 1) * hop + n_fft]

            X = librosa.stft(seg, n_fft=n_fft, hop_length=hop, window=win, center=False)
            D = librosa.stft(seg, n_fft=n_fft, hop_length=hop, window=gprime, center=False)
            C = librosa.stft(seg, n_fft=n_fft, hop_length=hop, window=win_ramp, center=False)

            sq = np.abs(X).astype(np.float64)
            np.square(sq, out=sq)                     # 原地平方，省一份临时
            sq_safe = sq + eps

            f_hat = freqs_base[:, None] - (np.imag(D * np.conj(X)) / sq_safe) * sr / (2.0 * np.pi)
            t_hat = (np.arange(c0, c1)[None, :] * hop + np.real(C * np.conj(X)) / sq_safe) / sr

            np.clip(f_hat, freqs_base[0], freqs_base[-1], out=f_hat)
            np.clip(t_hat, 0.0, t_max, out=t_hat)

            f_idx = np.searchsorted(freqs_base, f_hat.ravel()).clip(0, n_freqs - 1)
            t_hat *= sr / hop                          # 以下不再用 t_hat 的原值
            np.rint(t_hat, out=t_hat)
            t_idx = t_hat.astype(np.intp).clip(0, n_frames - 1)

            # 重分配只会把能量搬到附近几帧，所以块内只开一个覆盖实际落点的
            # 局部直方图（宽度 ≈ 块列数 + 几个帧），再按列切片加回全局累加器。
            # 直接 bincount 到全局长度的话，每块都要分配+清零 2×(n_freqs×n_frames)
            # 的数组（4 分钟素材就是 268 MB × 17 块），比整段算法还慢。
            t_lo = int(t_idx.min())
            t_hi = int(t_idx.max()) + 1
            width = t_hi - t_lo
            local = f_idx * width + (t_idx.ravel() - t_lo)
            span = n_freqs * width
            mag = np.sqrt(sq)
            acc[:, t_lo:t_hi] += np.bincount(
                local, weights=mag.ravel(), minlength=span).reshape(n_freqs, width)
            cnt[:, t_lo:t_hi] += np.bincount(
                local, minlength=span).reshape(n_freqs, width)

        acc /= np.maximum(cnt, 1.0)

        db = _to_db(acc, _amp_scale(win, n_fft, n_freqs), ref)     # 已是 float32
        times = (np.arange(n_frames) * hop / sr).astype(np.float64)
        return freqs_base.astype(np.float64), times, db

    # ------------------------------------------------------------------
    # Mel Spectrogram
    # ------------------------------------------------------------------
    def melspectrogram_db(
        self,
        n_mels: int = 512,
        n_fft: int = 4096,
        hop_length: int | None = None,
        fmin: float = 40.0,
        fmax: float | None = None,
        window: str = "hann",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute mel-scale spectrogram → dB.  Returns (mel_freqs, times, db)."""
        import librosa
        if self.data is None:
            raise RuntimeError("未加载音频")
        hop = hop_length or (n_fft // 8)
        audio = self.waveform
        fmax = fmax or (self.sample_rate / 2.0)

        S = librosa.feature.melspectrogram(
            y=audio, sr=self.sample_rate,
            n_mels=n_mels, n_fft=n_fft, hop_length=hop,
            fmin=fmin, fmax=fmax, window=window,
        )
        db = librosa.power_to_db(S, ref=np.max, top_db=None)
        mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=fmin, fmax=fmax)
        times = librosa.frames_to_time(
            np.arange(S.shape[1]), sr=self.sample_rate, hop_length=hop)
        return mel_freqs, times, db

    # ------------------------------------------------------------------
    # MFCC
    # ------------------------------------------------------------------
    def mfcc(self, n_mfcc: int = 13) -> np.ndarray:
        import librosa
        if self.data is None:
            raise RuntimeError("未加载音频")
        audio = self.waveform
        return librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=n_mfcc)

    # ------------------------------------------------------------------
    # RMS
    # ------------------------------------------------------------------
    def rms(self, frame_length: int = 2048, hop_length: int | None = None) -> np.ndarray:
        import librosa
        hop = hop_length or (frame_length // 4)
        audio = self.waveform
        return librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop)[0]

    # ------------------------------------------------------------------
    # Spectral Centroid
    # ------------------------------------------------------------------
    def spectral_centroid(self) -> tuple[np.ndarray, np.ndarray]:
        import librosa
        if self.data is None:
            raise RuntimeError("未加载音频")
        audio = self.waveform
        centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)[0]
        t = np.linspace(0, self.duration, len(centroid))
        return t, centroid

    # ------------------------------------------------------------------
    # Zero Crossing Rate
    # ------------------------------------------------------------------
    def zcr(self) -> tuple[np.ndarray, np.ndarray]:
        import librosa
        zcr = librosa.feature.zero_crossing_rate(self.waveform)[0]
        t = np.linspace(0, self.duration, len(zcr))
        return t, zcr
