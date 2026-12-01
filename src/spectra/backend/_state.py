"""Shared module-level state for the Spectra analyzer.

Contains FFTW wisdom management, STFT result cache, and utility functions
used across spectrum.py and core.py.  Imported by both modules — no circular
dependency because this module imports nothing from the rest of the package.
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
from collections import OrderedDict

import numpy as np

# ---------------------------------------------------------------------------
# FFTW wisdom persistence (lazy — loaded on first STFT call)
# ---------------------------------------------------------------------------
_wisdom_path = os.path.join(os.path.expanduser('~'), '.spectra', 'fftw_wisdom.pkl')
_wisdom_dirty = False
_wisdom_loaded = False
_wisdom_lock = threading.Lock()


def _ensure_wisdom() -> None:
    """One-time setup: enable pyfftw cache, set thread count, load wisdom."""
    global _wisdom_loaded, _wisdom_dirty
    if _wisdom_loaded:
        return
    with _wisdom_lock:
        if _wisdom_loaded:
            return

        import pyfftw
        pyfftw.interfaces.cache.enable()
        pyfftw.config.NUM_THREADS = os.cpu_count() or 4

        os.makedirs(os.path.dirname(_wisdom_path), exist_ok=True)

        try:
            import pickle
            if os.path.exists(_wisdom_path):
                with open(_wisdom_path, "rb") as f:
                    pyfftw.import_wisdom(pickle.load(f))
                _wisdom_dirty = True   # mark so flush knows wisdom is populated
        except Exception:
            pass

        if not _wisdom_loaded:
            try:
                _bundled = os.path.join(sys._MEIPASS, 'analyzer', 'fftw_wisdom.pkl')
                if os.path.exists(_bundled):
                    with open(_bundled, "rb") as f:
                        pyfftw.import_wisdom(pickle.load(f))
                    import shutil
                    shutil.copy2(_bundled, _wisdom_path)
            except Exception:
                pass

        _wisdom_loaded = True


def _flush_wisdom() -> None:
    global _wisdom_dirty
    if not _wisdom_dirty:
        return
    try:
        import pickle
        import pyfftw
        with open(_wisdom_path, "wb") as f:
            pickle.dump(pyfftw.export_wisdom(), f)
    except Exception:
        pass
    _wisdom_dirty = False


atexit.register(_flush_wisdom)

# ---------------------------------------------------------------------------
# STFT result cache
# ---------------------------------------------------------------------------
_stft_cache: OrderedDict = OrderedDict()
_stft_lock = threading.Lock()
_MAX_STFT_CACHE = 8


# ---------------------------------------------------------------------------
# Time-axis downsampling (shared by the batch and streaming paths)
# ---------------------------------------------------------------------------

def downsample_factor(raw_cols: int, target_max: int) -> int:
    """分组因子（1 = 不分组）。两条路径共用，保证同一文件时间分辨率一致。

    判据是内存而不是"列数必须 ≤ target"：分组会按比例丢掉时间分辨率，所以只在
    列数超过 ``2 × target`` 时才分组。自适应 hop 的文件通常会落到
    ``target + 1`` 列（4 分钟 / n_fft=2048 → 16409 列），差这一列就砍半分辨率
    没有收益；而 hop 被 n_fft 卡住的长文件（十几分钟以上）列数会线性增长，那时
    分组才是必需。

    选 ceil 而不是 floor 是为了不丢数据：floor 会让"尾组"退化成把剩余几千列压成
    一列（早期实现就这样，12.7 分钟以上的 standard 会把最后几分钟糊成一条）。
    """
    if target_max <= 0 or raw_cols <= 2 * target_max:
        return 1
    return -(-raw_cols // target_max)          # ceil


def downsample_columns(db: np.ndarray, times: np.ndarray, target_max: int):
    """整组取 max、时间取组内均值；尾组不足一组也单独成列（不丢数据）。

    与流式路径的 :func:`_max_reduce_with_carry` 同一语义（同一 factor、同一
    「整组 max」），区别只是这里拿到的是整段矩阵，可以直接用 reduceat 分组。
    """
    factor = downsample_factor(db.shape[1], target_max)
    if factor == 1:
        return db, times
    edges = np.arange(0, db.shape[1], factor, dtype=np.intp)
    out_db = np.maximum.reduceat(db, edges, axis=1).astype(np.float32, copy=False)
    sums = np.add.reduceat(times, edges)
    counts = np.diff(np.append(edges, len(times)))
    return out_db, (sums / counts).astype(np.float64)


# ---------------------------------------------------------------------------
# Streaming helper
# ---------------------------------------------------------------------------
def _max_reduce_with_carry(block, factor, carry):
    """Collapse *factor* adjacent columns via element-wise max.

    Args:
        block: ``(n_freqs, cnt)`` float32 ndarray — newly arrived columns.
        factor: how many raw columns to collapse into one output column.
        carry: ``(n_freqs, leftover)`` or ``None`` — columns left over
               from the previous block that haven't yet filled a full group.

    Returns:
        ``(reduced, new_carry)`` where *reduced* is ``(n_freqs, out_cnt)``
        and *new_carry* is ``None`` or the residual columns.
    """
    n_freqs, cnt = block.shape

    if carry is not None:
        block = np.column_stack([carry, block])
        cnt += carry.shape[1]

    out_cnt = cnt // factor
    leftover = cnt % factor

    if out_cnt > 0:
        usable = cnt - leftover
        reshaped = block[:, :usable].reshape(n_freqs, out_cnt, factor)
        reduced = reshaped.max(axis=2).astype(np.float32)
        new_carry = block[:, usable:].copy() if leftover > 0 else None
    else:
        reduced = np.empty((n_freqs, 0), dtype=np.float32)
        new_carry = block.copy()

    return reduced, new_carry
