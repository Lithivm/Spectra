# 构建、CI、批量导出

## 入口与依赖

- 根 `main.py` 是薄壳：`from spectra.__main__ import main`，未装成包时把 `src` 挂上 `sys.path`。
- 装成包后走 `pyproject.toml` 的 `[project.gui-scripts] spectra = "spectra.__main__:main"`。
- `spectra/__main__.py`：建 `QApplication`（Fusion 风格）、设窗口图标、装日志（`~/.spectra/crash.log`，5 MB × 3 滚动）、`sys.excepthook` + `threading.excepthook` 双兜底，然后开事件循环。启动阶段每个节点都 `print` 一行，方便从控制台定位卡在哪。
- 依赖：PyQt6、PyAV、numpy、scipy、librosa、soundfile、pyfftw、pyloudnorm、mutagen、sounddevice、PyOpenGL。`requirements.txt` 里还有 matplotlib / numba（前者仅供开发期对拍色板，后者是 librosa 的懒加载依赖）。

## 延迟加载

启动路径的规则是"顶层只 numpy"，重库在首次使用时导入：

| 库 | 首次导入处 |
| --- | --- |
| `pyfftw` | `_state._ensure_wisdom()` / `_flush_wisdom()` |
| `librosa` | `core._ensure_librosa()`（`load()` 里调用）+ `spectrum.py` 各方法内 |
| `scipy.signal` | `quality._detect_high_freq_cutoff()`；`loudness.py` 顶层保留（`firwin`/`lfilter` 是热路径） |
| `pyloudnorm.iirfilter` | `loudness.k_weight_coeffs()`（只要系数，计算路径是本地实现） |
| `AudioAnalyzer` | `main_window._LoadWorker.run()` / `_BatchWorker.run()` |

实测冷导入代价（Python 3.13 / i5-7200U）：numpy 0.30 s、scipy 0.43 s、av 0.32 s、librosa 0.07 s（本身已 lazy）。UI 启动先建窗口、再后台 preload，就是这个原因。

## PyInstaller — `spectra.spec`

- `pathex=['src']`，入口 `main.py`；`console=False`（生产），崩溃靠 `~/.spectra/crash.log`。
- `datas`：`collect_data_files('mutagen')`、`src/spectra/assets/{logo,logo_mark}.png`（→ `assets`）、`src/spectra/frontend/shaders/spectrogram.{vert,frag}`（→ `spectra/frontend/shaders`，运行时从 `_MEIPASS` 读）。
- `hiddenimports`：`pyloudnorm`、`pyfftw`、`pyfftw.interfaces`、`pyfftw.interfaces.scipy_fft`、`scipy.signal`、`scipy.special.cython_special`、`sklearn.utils._cython_blas`（内部 API，升级 sklearn 要复核）、`soxr`。
- **`numba` 不能进 `excludes`**：librosa 懒加载依赖它，排掉就是运行时 ImportError。
- `excludes` 里有 matplotlib / tkinter / torch / pytest 等；`upx_exclude` 排 `.pyd` 和 numpy/scipy DLL（压缩会坏）。
- `_state._ensure_wisdom()` 里还留着读 `sys._MEIPASS/analyzer/fftw_wisdom.pkl` 的分支，但 spec 不打包这个文件、路径也是重构前的 `analyzer/` —— 属于死代码，实际靠 `~/.spectra/fftw_wisdom.pkl` 和 `FFTW_MEASURE` 现场测量。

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

新版本破我们的典型例子（都已处理）：librosa 1.0 删了 `set_fftlib` → `core._ensure_librosa()` 改成 `hasattr` 兼容（1.0 的 FFT 后端不可换，只影响 librosa 自己的 STFT；热路径 `spectrogram_db_streaming` 直接用 pyfftw）。

## 依赖升级的坑（实测）

- `librosa 1.0` 删了 `set_fftlib`。`core._ensure_librosa()` 现在用 `hasattr` 兼容：1.0 跳过 FFTW 接线（它自己的 FFT 后端不再可换），老版本照旧接。mel 口径不变（仍是 Slaney，`tests/test_scales.py` 对 librosa 默认值做了断言）。实测 1.0.1 下 226 个用例全绿。
- PyAV 各版本 `frame.to_ndarray()` 对 packed（非 planar）格式一直返回 `(1, samples*channels)`；升级 PyAV 不会替你修正声道解包（`_frame_to_channels()` 按 `is_planar` 分流，见 backend.md）。
