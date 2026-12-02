# Spectra

本地音频分析桌面工具：解码 → 声谱图（OpenGL）→ 播放 → 质量分析。目标用户是音乐爱好者与 HiFi 发烧友。

PyQt6 + PyAV + numpy/scipy（DSP 自实现，不依赖 librosa），Python ≥3.10，源码全部在 `src/spectra/`（`backend/` 解码与分析，`frontend/` Qt 与 OpenGL）。详细设计意图在 `docs/architecture/` 下的三份文档，改代码前读对应那份。

## 命令

```bash
python main.py                    # 开发运行（未 pip install 也能跑，薄壳会挂上 src）
pip install -e . && spectra       # 装成包后走 entry point
pytest tests/ -q                  # 全部测试（pyproject 已设 pythonpath=src）
QT_QPA_PLATFORM=offscreen pytest tests/test_main_window.py -q   # 无头跑 UI 测试（CI 同款）
ruff check --select=E,F,W --ignore=E501,E402,F405,F403 .        # lint（CI 用的就是这条）
pyinstaller spectra.spec          # 打包，见 docs/architecture/build.md
```

## 硬性约束

1. **门面**：外部只 `from spectra.backend.core import AudioAnalyzer`，mixin 是内部实现，别从 UI 或测试直接引。
2. **STFT 缓存键**：只经 `_cache_key()` / `cached_result()` 生成。hop 由文件长度决定，调用方自拼的键必然对不上。
3. **mel 常量单源**：`src/spectra/backend/scales.py`（Slaney 分段）。`spectrogram.frag` 里的 `hz_to_mel`/`mel_to_hz` 是它的镜像，改常量必须两处同改，`tests/test_scales.py` 钉住两侧。
4. **QThread worker**：一律经 `_start_worker(worker, owner)` 启动。wrapper 被 GC 时线程还在跑 = sip 析构运行中的 QThread = 原生崩溃，栈顶会落在 `app.processEvents()`（看着不像 GC）。
5. **Qt 信号槽**：主线程回调加 `@safe_slot`。
6. **文案 / 颜色 / 图标 / 按钮样式**：分别走 `lang.t("中文", "English")`、`styles` 的 token、`icons.render_icon()`、`styles.btn_qss(变体)`。widget 里不写 hex、不写第二套按钮 QSS；改 token 前读 `docs/architecture/frontend.md` 的设计系统一节（对比度下限由 `tests/test_contrast.py` 钉着）。
7. **重量级库延迟导入**：模块顶层只许 numpy（以及自家 `scales` / `dsp`）；scipy.* / pyfftw / pyloudnorm 在函数内导入（原因见 `docs/architecture/build.md` 的启动耗时）。
8. **播放位置存秒**：换通道/采样率时按秒折帧，不存帧号。
9. **测试素材现场生成**：`tests/conftest.py` 的 `audio_path` / `tagged_audio_path` 写临时文件，仓库不放二进制 fixture。"只在极值才走"的分支靠调小常量逼出来（`TARGET_FRAMES`、`block_cols`），别造长素材。

## 参考文档

| 要改的东西 | 先读 |
| --- | --- |
| 解码、STFT、质量分析、配色、频率刻度 | `docs/architecture/backend.md` |
| 渲染器、坐标轴、播放引擎、输出通道、无边框窗口、i18n | `docs/architecture/frontend.md` |
| 打包、CI、延迟加载、批量 CSV、发布 | `docs/architecture/build.md` |
| 提 issue、标签、领域术语 | `docs/agents/issue-tracker.md`、`docs/agents/triage-labels.md`、`docs/agents/domain.md` |
