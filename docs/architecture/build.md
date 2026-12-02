# 构建、CI、批量导出

## 入口与依赖

- 根 `main.py` 是薄壳：`from spectra.__main__ import main`，未装成包时把 `src` 挂上 `sys.path`。
- 装成包后走 `pyproject.toml` 的 `[project.gui-scripts] spectra = "spectra.__main__:main"`。
- `spectra/__main__.py`：建 `QApplication`（Fusion 风格）、设窗口图标、装日志（`~/.spectra/crash.log`，5 MB × 3 滚动）、`sys.excepthook` + `threading.excepthook` 双兜底，然后开事件循环。启动阶段每个节点都 `print` 一行，方便从控制台定位卡在哪。
- 依赖：PyQt6、PyAV、numpy、scipy、soundfile、pyfftw、pyloudnorm、mutagen、sounddevice、PyOpenGL。`requirements.txt` 里还有 matplotlib（仅供开发期对拍色板）。
- **不依赖 librosa**（也不依赖它的 numba/llvmlite）：STFT / mel / MFCC / RMS / ZCR / centroid 全在 `backend/dsp.py` 里用 numpy+scipy 实现，数值与 librosa 0.11 逐位一致（`tests/test_dsp.py` 冻结参考值）。去掉它的直接收益：冻结包里少了 llvmlite 那个 115 MB 的 DLL。

## 延迟加载

启动路径的规则是"顶层只 numpy"，重库在首次使用时导入：

| 库 | 首次导入处 |
| --- | --- |
| `pyfftw` | `_state._ensure_wisdom()` / `_flush_wisdom()` |
| `scipy.fft` / `scipy.signal` / `scipy.ndimage` | `core._preload_dsp()`（`load()` 里调用 + 启动后台 preload）+ `dsp.py` / `loudness.py` |
| `scipy.signal` | `quality._detect_high_freq_cutoff()`；`loudness.py` 顶层保留（`firwin`/`lfilter` 是热路径） |
| `pyloudnorm.iirfilter` | `loudness.k_weight_coeffs()`（只要系数，计算路径是本地实现） |
| `AudioAnalyzer` | `main_window._LoadWorker.run()` / `_BatchWorker.run()` |

实测冷导入代价（Python 3.13 / i5-7200U）：numpy 0.30 s、scipy 0.43 s、av 0.32 s。UI 启动先建窗口、再后台 preload（`_PreloadWorker` → `_preload_dsp()`），就是这个原因。

## PyInstaller — `spectra.spec`

- `pathex=['src']`，入口 `main.py`；`console=False`（生产），崩溃靠 `~/.spectra/crash.log`。
- `datas`：`collect_data_files('mutagen')`、`src/spectra/assets/{logo,logo_mark}.png`（→ `assets`）、`src/spectra/frontend/shaders/spectrogram.{vert,frag}`（→ `spectra/frontend/shaders`，运行时从 `_MEIPASS` 读）。
- `hiddenimports`：`pyloudnorm`、`pyloudnorm.iirfilter`、`pyfftw`、`pyfftw.interfaces`、`scipy.signal`、`scipy.special.cython_special`。
- `excludes` 分三组：项目不用的 UI/科学计算大件（matplotlib / tkinter / torch / pytest …）、**打包机上装着但项目从不 import 的重包**（polars / pandas / sklearn / boto3 / lxml / cryptography …，见下节）、以及已移除的 DSP 依赖（librosa / numba / llvmlite / soxr / pooch …）。保留后两组是为了防复发：换台打包机同样干净。
- `upx=False`：UPX 一直不在 PATH，旧 spec 的 `upx=True` + `upx_exclude=['*.cp310-*.pyd']` 是空转（而且 CPython 已经是 3.13）。
- 软件 OpenGL 回退 DLL（`opengl32sw.dll`，19.7 MB 原始 / 7.3 MB 压缩）在 spec 里被过滤掉：它只服务没有硬件加速的机器，去掉后 Qt 回退到系统 `opengl32.dll`。
- `_state._ensure_wisdom()` 里还留着读 `sys._MEIPASS/analyzer/fftw_wisdom.pkl` 的分支，但 spec 不打包这个文件、路径也是重构前的 `analyzer/` —— 属于死代码，实际靠 `~/.spectra/fftw_wisdom.pkl` 和 `FFTW_MEASURE` 现场测量。

## 体积（2026-12 实测）

| 版本 | 解压后 | 发布包 |
| --- | --- | --- |
| 1.6.0（librosa + 打包机污染） | 685 MB | 264 MB（zip deflate） |
| 现在 | 254 MB | **100 MB**（zip deflate · 9）/ **63 MB**（7z LZMA2 · solid） |

压缩后的大头与去留：

| 项 | 压缩后 | 处置 |
| --- | --- | --- |
| polars | 50 MB | 零引用，`excludes` |
| llvmlite | 40 MB | numba ← librosa；DSP 自实现后一起消失 |
| botocore / pandas / sklearn / PIL / lxml / cryptography | ~40 MB | 零引用（静态分析顺条件导入收的），`excludes` |
| PyAV `av.libs` | 25 MB | **省不掉**：`avcodec-62.dll` 硬链接 19 个 DLL（含 libx265 / SvtAv1Enc / x264），删任一个加载失败 |
| scipy | 30 MB | 基本省不掉：`scipy.signal` 会拉起 optimize / sparse / spatial / stats；`_highspy` 也不能排（见上） |
| 两份 OpenBLAS（numpy.libs + scipy.libs） | 12.7 MB | 不能合并：文件名/ABI 不同（`libscipy_openblas64_` vs `libscipy_openblas`） |
| `Spectra.exe`（PYZ） | 31 MB → 9 MB | 随上面那些纯 py 一起缩 |

**换机器打包仍然有效**：`excludes` 里那两组名字就是为此留的（干净 venv 打包也一样干净）。

## CI — `.github/workflows/`

- `test`（windows-latest, Python 3.10）：`pip install -e ".[dev]"`（走 pyproject 的版本约束）后 `QT_QPA_PLATFORM=offscreen PYTHONPATH=src pytest tests/ -v`。
- `dependabot`（`.github/dependabot.yml`，每周）：有新版本（含大版本）就开 PR，CI 在 PR 上验。
- `lint`（ubuntu-latest）：`ruff check --select=E,F,W --ignore=E501,E402,F405,F403 .`。
- 测试文件：`test_analyzer.py`（算法）、`test_main_window.py`（UI slot）、`test_playback.py`（播放引擎）、`test_output_devices.py`（通道数据层，脱机）、`test_scales.py`（mel 常量）、`test_worker_lifetime.py`（worker 收尾时序）、`test_load.py` + `test_load_fallback.py`（解码契约与 ffmpeg 兜底）、`test_metadata.py`（标签映射）、`test_core_load.py`（门面集成）、`test_view_and_branches.py`（视图数学与极值分支）、`test_anim.py`（动效语义）。
- **仓库不放音频素材**：`tests/conftest.py` 的 `audio_path` / `tagged_audio_path` 现场写临时文件（声道数、subtype、任意声道数组都可指定）。

## 批量分析 — `backend/batch.py`

`flatten_analysis(metadata, quality, filepath)` 把元数据 + 质量分析压成一行；`export_batch_csv()` 用固定的 `BATCH_COLUMNS` 写 UTF-8-BOM CSV。所有列始终填（缺值给默认），避免导出时 KeyError —— 加列就改 `BATCH_COLUMNS` 和 `flatten_analysis` 两处。

## 版本与发布

- 版本号在 `pyproject.toml`；发版说明在 `docs/release-notes/v<version>.md`。改版本号与写说明同一次提交，tag 由维护者打。

## 依赖策略

**只写下界，不写上界。** 理由：

- 发出去的 exe 是 PyInstaller 冻结依赖，终端用户完全不经过 pip —— 上界对用户没有意义。
- 开发者与 CI 装的都是"下界内的最新版"，破了就是 CI 红 → 修代码。**测试才是防线，版本号不是**：上界不会阻止破坏，只会把"何时发现"推迟到改 pyproject 的那天，同时制造依赖冲突。
- 真要可复现构建，正确的工具是发布时的锁文件/冻结产物，而不是在 `pyproject.toml` 里猜未来。

新版本破我们的典型例子（都已处理）：numpy 在 `optimize=2`（`-OO`）下启动即崩 —— `numpy/_core/overrides.py` 用 `add_docstring(func, func.__doc__)` 注册 API，docstring 被剥掉后是 `None`，报 `TypeError: argument docstring of add_docstring should be a str`。所以 `spectra.spec` 的 `optimize` 只能是 0。

## 依赖升级的坑（实测）

- `librosa 1.0` 曾删掉 `set_fftlib`（FFT 后端不再可换）—— 这条已经在 2026-12 失去意义：librosa 整个被移出依赖，DSP 改由 `backend/dsp.py` 承担。slaney 口径仍由 `tests/test_scales.py` 的冻结参考值钉住。
- `scipy.optimize._highspy` **不能进 `excludes`**：`scipy.optimize` 的 `__init__` 顶层就 import `_linprog_highs` → `_highspy`，排掉启动即 `ModuleNotFoundError`（实测）。它 6.4 MB，省不掉。
- PyAV 各版本 `frame.to_ndarray()` 对 packed（非 planar）格式一直返回 `(1, samples*channels)`；升级 PyAV 不会替你修正声道解包（`_frame_to_channels()` 按 `is_planar` 分流，见 backend.md）。
