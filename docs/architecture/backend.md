# 后端：解码与分析

`src/spectra/backend/`，对外只暴露 `core.AudioAnalyzer`（门面，继承 `_SpectrumMixin` + `_QualityMixin`）。

| 模块 | 职责 |
| --- | --- |
| `core.py` | 门面：`load` / `waveform` / `info`，`_preload_dsp()` 预热 scipy / pyfftw / FFTW wisdom |
| `load.py` | PyAV 解码（主）+ ffmpeg 子进程（兜底） |
| `metadata.py` | mutagen 多格式元数据，内部统一成 `str → Any` |
| `_state.py` | FFTW wisdom 持久化、STFT 缓存（`OrderedDict` 手动 LRU，`_MAX_STFT_CACHE = 8`）、`_max_reduce_with_carry` |
| `dsp.py` | 自实现的 DSP 原语：STFT、窗、mel 滤波器组、MFCC、RMS/ZCR/centroid（数值与 librosa 0.11 逐位一致，`tests/test_dsp.py` 钉参考值） |
| `spectrum.py` | 多分辨率、相位重分配、流式渲染，以及把 mel/MFCC/RMS/ZCR 包成 mixin 方法 |
| `quality.py` | 削波、高频截止、TT DR、LUFS、true peak |
| `loudness.py` | EBU R128 原生采样率实现（K 权重 + 分块流式 + polyphase 真峰值），被 quality 调用 |
| `scales.py` | Slaney mel 刻度，CPU 侧唯一实现 |
| `convert.py` / `output_devices.py` | 播放侧数据层：声道准备、量化、输出通道枚举（不 import sounddevice，可脱机单测） |
| `palette.py` | 配色 LUT 与亮度曲线，纯 numpy，零 Qt / 零 matplotlib |
| `batch.py` | 批量分析 → CSV 行 |

## 解码 — `load.py`

```
load_audio(path) -> (data: (channels, samples) float32, sample_rate, source_format)
```

- 主路径 PyAV：按帧解码、目标数组预分配、逐块拷贝（不用 `concatenate` 的临时拷贝）。
- **packed vs planar**：PyAV 的 `frame.to_ndarray()` 对 packed 格式（`s16` / `flt` 这类交织布局，所有 PCM 格式都这样）返回 `(1, samples*channels)`，planar 格式（`s16p` / `fltp`）才是 `(channels, samples)`。`_frame_to_channels()` 按 `frame.format.is_planar` 分流，packed 走 `reshape(-1, ch).T`。不拆就会解成双倍长度的单声道（`tests/test_load.py` 钉死）。声道数由帧布局决定，中途变化只记日志并跳过该帧。
- PyAV 失败 → `ffprobe` 探参数 + `ffmpeg -f f32le pipe:1` 子进程兜底；`source_format` 取 ffprobe 的 `sample_fmt`（探测失败才是 `None`）。这条兜底路径由 `tests/test_load_fallback.py` 用假 `subprocess.run` 覆盖，不需要装 ffmpeg。
- `source_format` = 首帧 `frame.format.name`，只对非 float32 帧记录（float 源没有量化步长可算，削波走 0.9999 门限）；削波判定靠它算 LSB。
- 支持：FLAC / OPUS / WAV / MP3 / M4A / AAC / WMA / APE / OGG / TTA / AIFF（`SUPPORTED_EXTENSIONS`）。

## 元数据 — `metadata.py`

mutagen 多格式解析，输出**英文键**（`title` / `artist` / `album` / `year` / `genre` / `track` / `disc` / `composer` / `publisher` / `key` / `encoder` / `comment` / …）。这是对外契约：`batch.py` 的 CSV 列、`core.info()`、元数据面板都按它取值。

显示名只在 `metadata.TAG_LABELS` 里写一次（`键 → (中文, English)`），UI 与 `info()` 都经 `tag_label(key)` 取 —— 加新标签时改 `_MAPS` + `TAG_LABELS` 两处，`tests/test_metadata.py` 会检查 `_MAPS` 里的每个值都有显示名。

## 频谱 — `spectrum.py`

### STFT 与 dB

- `stft()` 是薄封装（`dsp.stft`），`spectrogram_db()` 才是入口：`mode="standard" | "multi" | "reassign"`，`ref="dbfs" | "peak"`。
- `_amp_scale()` 把每 bin 的幅度还原成相对满量程，**先算幅度、最后统一转 dB**（三频段不再各自归一）。
- hop 自适应：`_resolve_hop()` 取 `max(n_fft//8, min(n_fft, sr*duration/TARGET_FRAMES))`，`TARGET_FRAMES = 16384`，让长文件列数封顶。

### 多分辨率（`multi`）

三频段重叠拼接：低频 0–320 Hz（`n_fft=8192`）、中频 320–2800 Hz（`2048`）、高频 2800 Hz–Nyquist（`512`）。

三频段统一落到最细的公共行网格（`n_fft=8192` 的 4097 行，间距 `sr/8192`）：各频段按最近行映射，重叠区逐行取 max。换成网格的理由：早期版本把三段的行首尾相接，`freqs` 在段边界会倒退（48 kHz 文件在第 54、178 行），Y 轴和 cursor 读到错频率；网格版 `freqs` 严格单调，shader 也不用按行查 LUT。

**hop 与内存**：hop = `max(512, ceil(n / TARGET_FRAMES))`。固定 512 会让 10 分钟曲目攒出 4097 × 51700 的网格（847 MB），在 8 GB 机器上直接 MemoryError。

**分块**：每个频段按 512 列一块、`center=False` 跑在预 pad 过的整段信号上，块起点偏移 `pad − n_fft//2`，让每一列保持它在 `center=True` 下应有的窗中心；结果用 rolling max 累进 `acc`。只有 `(n_rows, n_cols)` 的累加器随曲目长度增长。

### 相位重分配（`reassign`）

iZotope RX 风格（Auger–Flandrin, IEEE TASSP 1995）。三路 STFT：

- `S` 原始窗；`D` 窗导数 → 频率修正 `f̂ = f_k − Im(D·conj(X))/|X|² × sr/2π`
- `C` 窗 × 局部时间斜坡 → 群延迟 `t̂ = j·hop/sr + Re(C·conj(X))/|X|² / sr`

`Re` 是群延迟、`Im` 是频率修正 —— 符号和缩放已用啁啾真值校过，别凭直觉改。

**按帧分块**：每个 slot 的重分配互相独立，所以三路 STFT 按 `_REASSIGN_BLOCK_FRAMES`
（2048）列一块算，只保留 `(n_freqs, n_frames)` 的 acc/cnt 累加器。整段同时持有三份
complex STFT + 十几个 float64 临时量，4 分钟素材要 2.05 GB；分块后 0.67 GB 且
**不随时长增长**（实测 10 分钟同样 0.70 GB）。块大小是纯实现细节：`tests/test_analyzer.py`
钉了"换块大小结果逐位相同"。

分块用 `center=False` 跑在预 pad 的信号上（起点偏移 `pad − n_fft//2` 对齐窗中心），
因此头尾几列是真帧 —— 整段 `center=True` 的补零帧在头 `ceil(n_fft/2/hop)` 列幅度会减半；
分块版顺带把它们算对了（内部列与整段实现逐位相同，`TestMultiMatchesSinglePassReference` 钉着）。

### 流式渲染（UI 的 standard 路径）

`spectrogram_db_streaming(n_fft, block_cols=64, on_init, on_block, cancel_check)`：文件太短（`raw_cols < block_cols*2`）返回 `None` 让调用方回退非流式。pyfftw 批量 plan 一次建好，`(n_fft, block_cols)` 时间缓冲 → `(n_freqs, block_cols)` 频域缓冲；列数超 `TARGET_FRAMES` 时按整数因子 downsample，跨 block 的余数由 `_max_reduce_with_carry` 带着（组内取 max，不丢列）。

### 缓存（`_state.py`）

- 键由 `_cache_key()` 单点生成：`(filepath, (size, mtime_ns), mode, n_fft, hop, window, ref)`；UI 快路径用 `cached_result()`。
- 手动 LRU（`_MAX_STFT_CACHE = 8`），`_stft_lock` 保护；`invalidate_cache(mode, n_fft)` 用于"重新算一遍"（换 palette 时让滚动填充动画重播）。
- FFTW wisdom 落在 `~/.spectra/fftw_wisdom.pkl`，`atexit` 落盘。

## 质量分析 — `quality.py`

- **削波**：多声道独立 flat-top 检测，门限**位深感知**——整数量化格式 `1.0 − 2·LSB`（s16 → 0.99994），float / 未知格式 0.9999。写死的 0.999 在 16 bit 下距满刻度不到 2 LSB，实测误报 160 次。硬/软分类用 `np.ptp` 平坦度 + `2·LSB` 门限，双桶统计（单样本 / 多样本），返回 `channels_affected` 和 `single_sample_count`。
- **高频截止**：`scipy.signal.welch`（nperseg 8192, noverlap 4096）全文件一次，确定性（无随机采样）。噪底取 P5，信号参考取 2–12 kHz 的 P90。置信度三因子：对比度 0.4 + 频谱斜率 0.35（dB/oct，上 1/3 频段线性回归）+ Gibbs ringing 0.25（截止点 ±10% 处趋势偏差 >3 dB）。
- **动态范围（TT DR）**：K 加权 300 ms 窗、无重叠、逐块响度的 P95 − P10，**不门控**，`dr_basis = "TT_DR_300ms_ungated"`。LRA 是另一个读数（3 s 块 + 门控），两者别混。
- **LUFS（EBU R128）**：`loudness.py` 在**原生采样率**上设计 K 权重（降到 12 kHz 会让 16.8 kHz 高架整段被削）；分块 + cumsum，滤波器状态跳块连续、块网格对齐 hop，与整段直算一致（maxdiff 1e-13）；门控 −70 LUFS 绝对 + −10 LU 相对。
- **True Peak**：polyphase FIR（4× 过采样）全频带，分块与整段同 taps 结果一致；`sr < 16 kHz` 返回 `None`。`analyze_quality()` 只算一次，传给 `_measure_loudness()` 复用。

## 频率刻度 — `scales.py`

mel 口径 2026-10 定为 **Slaney**：1 kHz 以下线性（`F_SP = 200/3` Hz per mel），以上对数（`LOGSTEP = ln(6.4)/27`），1 kHz 处 mel = 15。Y 轴刻线、cursor 读数、mel 滤波器组（`dsp.mel_filter`，Slaney 带宽归一）三者同一口径。

选 Slaney 的理由：形状（低频等宽段 + 高频对数段）与临界带宽同构，比 HTK 单式更贴基准（相对 1 kHz 的每单位带宽倍数：2 kHz 2.00 vs Bark 1.98、10 kHz 10.0 vs 13.7；HTK 是 1.59 / 6.29），高频空间更大，利于看截止与 ringing。代价：1 kHz 有折点（两侧斜率差 3%）；和 torchaudio（默认 HTK）对拍 MFCC 要显式 `mel_scale='slaney'`，还得固定滤波器组归一化（本项目 `dsp.mel_filter` 按带宽归一，torchaudio 默认不归一）。

bark 用 Zwicker & Fastl：`13·atan(0.00076f) + 3.5·atan((f/7500)²)`，shader 里 Newton–Raphson 4 次迭代反解。

## 配色 — `palette.py`

唯一配色数据源（纯 numpy）。所有曲线参数集中在两个常量：

```python
SPECTRA_CURVE = {"power": 0.5, "lo": 0.15, "span": 0.70}
LINEAR_CURVE  = {"power": 1.0, "lo": 0.0,  "span": 1.0}
```

`set_palette()` 零硬编码：LUT 由 `_STOPS_TABLE` 的硬编码色标线性插值（色标采样自 matplotlib 原版），因此打包时排掉 matplotlib 是安全的。dB 范围 −120…0。spectra 的首点 = `BG_CANVAS`（纯黑），shader 用 `u_floor` 把未填充区淡到同一个值。

## 实测性能（2026-12，i5-7200U / Python 3.13 / numpy 2.2 / pyfftw）

4 分钟 44.1 kHz 立体声（84.7 MB float32）：

| 操作 | 耗时 | 峰值内存 |
| --- | --- | --- |
| 流式 STFT（standard，UI 路径） | 1.6 s | — |
| `multi` | 8.6 s | +0.73 GB |
| `reassign` | 10.3 s | +0.67 GB |
| `analyze_quality()` | 10.3 s（1 分钟素材 2.6 s，线性） | — |

10 分钟素材：`multi` 5.5 s / +0.76 GB（hop 自适应后列数仍封顶 16384），`reassign` 11.0 s / +0.70 GB（按帧分块后不再随时长增长）。

cProfile 显示 >95% 时间在 numpy/scipy C 内核里（`np.correlate`、`scipy.signal.lfilter`、`scipy.signal.spectrogram`、`r2c` FFT），Python 层开销可忽略。想加速只能改算法（少几趟遍历、按声道并行），换语言没用。

## dB 转换

`_to_db()` 全程原地运算（`np.multiply(..., out=)` / `maximum` / `log10` / `*20`）：dB 矩阵本身是 268 MB 量级，链式临时数组会一次多占 1 GB。入参 `mag` 不会被改动。
