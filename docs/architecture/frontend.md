# 前端：Qt、OpenGL、播放

`src/spectra/frontend/`。UI 只通过 `spectra.backend.core.AudioAnalyzer` 和
`backend.output_devices` 数据层跟后端打交道。

| 模块 | 职责 | 备注 |
| --- | --- | --- |
| `main_window.py` | `MainWindow`：装配 + 信号接线 | 只做"把两边接起来"，构造细节在各 mixin |
| `workers.py` | 7 个 QThread + `safe_slot` / `_start_worker` / `_RUNNING_WORKERS` | 唯一能原生崩溃的区域，独立模块便于单测 |
| `toolbar.py` | `ToolbarMixin`：品牌区、控件、快捷键、状态栏 + 三个 QSS 工厂 | 属性契约 = 方法里赋值的 `self._*` |
| `output_channel.py` | `OutputChannelMixin`：展开列表、行文案缩字、状态栏栏位、启动探测 | 同上 |
| `window_chrome.py` | `_RootWidget` / `_TitleBarCard` / `_StatusBar` / `FramelessInteractor` / `_card` / `unique_name` | 纯 Qt 几何，零应用状态 |
| `slider.py` | `_PlaybackSlider` | 自绘，只吃 value range + 可见窗口 |
| `spectrogram_widget.py` | `SpectrogramGLWidget`：纹理、着色器、LUT、流式上传 | 渲染与 GL 状态 |
| `axes.py` | Y/X 轴、dB 色条 | 纯 QPainter，view 窗口走参数 |
| `view_state.py` | 缩放窗口、像素↔频率/时间、dB 采样 | **纯函数，零 Qt**，可直接单测 |
| `playback_engine.py` | sounddevice 输出、通道切换、直通/回退 | 见下节 |
| `metadata_panel.py` | 右侧元数据面板 | 用引用列表重译，不遍历布局树 |
| `anim.py` / `icons.py` / `styles.py` / `lang.py` | 动效 / SVG 图标 / 设计 token / i18n | 全局单源 |

mixin 的代价是属性耦合：`ToolbarMixin` / `OutputChannelMixin` 不持有状态，只在方法里
读写宿主窗口的 `self._*`。每个 mixin 的模块 docstring 列出了它依赖的属性 —— 加字段时
同步更新那份清单，别让契约只活在代码里。


## 设计系统（token 与组件样式的单一来源）

`styles.py` 是颜色的唯一来源，`fonts.py` 负责把字体栈装进 `QFont`（QSS 用字符串栈，
`QPainter` 用 `QFont.setFamilies()`）。规则不是审美偏好，每一条都有可验证的后果：

1. **灰阶必须中性（R=G=B）**。历史问题：底偏冷（`R34 G37 B38`）、字偏暖（`R240 G237 B232`），
   画面发闷。语义色（成功/警告/错误）保留色相 —— 它们是信号，不是背景。
2. **没有彩色强调色**：界面是黑灰白同色系，主次只靠明度与字重。`ACCENT` 是"更亮的灰"
   （hover 描边 / 选中 / 进度填充），`btn_qss("primary")` 也只是描边亮一档 + 字重 600。
   唯一的彩色是语义色（成功/警告/错误），它们是信号不是装饰。
   播放线用中性白（`PLAY_CURSOR`）：压在彩色声谱图上，任何色相都会糊。
3. **层级靠字重，不靠字号**：正文 11 / 次级 11 / 标题 13，用 400 / 600 / 700 拉开；
   字号最小 10px（轴刻度）。
4. **间距走 4px 网格**（`SPACE_1..6` = 4/8/12/16/24/32），布局里不写裸数字。
5. **等宽数字**：数值列用 `FONT_MONO` 并右对齐；cursor 读数定宽（位数变了框不跳）。
6. **对比度有下限**：正文 ≥12:1、次级 ≥6.5、三级（功能标签）≥4.5；描边 ≥1.3（1.04 等于没画）。
   这些由 `tests/test_contrast.py` 钉住 —— 改 token 会直接红。
7. **按钮只有三个变体**：`styles.btn_qss("primary" | "default" | "ghost")`，加
   `window_btn_qss()`（窗口控制，关闭键 hover 变红）。widget 里不再各写一套 QSS。

组件落位：

| 用途 | 取什么 |
| --- | --- |
| 主路径操作（打开文件、导出 CSV） | `btn_qss("primary")` |
| 常规操作（播放、输出通道） | `btn_qss("default")` / `output_btn_qss()` |
| 低权重（保存 PNG、中/EN、取消、窗口控制） | `btn_qss("ghost")` / `window_btn_qss()` |
| 下拉框 | 全局 `combo_qss()`（`APP_STYLESHEET` 里注入，含 focus 描边） |
| 菜单 | `menu_qss()`（QMenu 不吃全局样式） |
| 工具栏里的控件名 | `label_qss()`（`TEXT_DIM`，5.1:1） |

**没有 focus-visible 概念**：Qt 只有 `:focus`，所以给 combo 设了强调色描边；按钮沿用
hover 态（`play_btn` 显式 `NoFocus`，因为空格键要触发播放）。

### 看改动效果

`python tools/ui_shot.py out.png` 在 offscreen 平台渲染整窗（自动装系统字体、等淡入动画、
冲一遍 `deleteLater`）。声谱图区域会是空的（没有 GL 上下文）—— 这工具看的是 chrome、
排版和配色，不是渲染结果。也可以传第二个参数指定音频文件。

## 组件树

```
MainWindow (QMainWindow, FramelessWindowHint)
├── _TitleBarCard（toolbar：空白处拖拽移窗、双击最大化）
│   logo + "Spectra" │ open │ play │ output_btn │ palette │ mode │ fft │ yscale │ save │ lang │ — □ ×
├── central_widget
│   ├── left
│   │   ├── wave_card  → WaveformWidget
│   │   └── spec_card  → QGridLayout
│   │       ├── filename_widget            (row 0, col 0–2)
│   │       ├── _YAxisWidget               (row 1, col 0, w=36)
│   │       ├── SpectrogramGLWidget        (row 1, col 1) + _empty_hint 叠加层
│   │       ├── _ColorBarWidget            (row 1, col 2, w=36)
│   │       ├── _PlaybackSlider            (row 2, col 0–2, h=20)
│   │       └── _XAxisWidget               (row 3, col 0–2, h=36)
│   └── MetadataPanel (w=310)
└── status_bar（左：文件信息；右：_output_label 协议 · 模式 · 设备名）
```

轴、色条、声谱图三者 `pad_top=0, pad_bot=0`，滑块绘制也用 `styles.SIDE`，靠这条对齐。

## 渲染器 — `spectrogram_widget.py`

`SpectrogramGLWidget(QOpenGLWidget)`：dB 矩阵作为 `GL_R32F` 2D 纹理上传，GLSL 片元着色器负责 Y 轴映射 + 配色查表。着色器外置在 `shaders/spectrogram.vert` / `.frag`（打包时进 datas）。

- **视图状态**：`_view_t0/_view_t1`、`_view_f0/_view_f1` 四个值经 uniform 下推，缩放全在 GPU 端。
- **流式加载**：`begin_stream(n_freqs, total_cols, freqs, duration)` → `push_block(c0, blk)` → `end_stream(full_db)`。纹理初值 −120 dB、`GL_NEAREST`；`u_filled_cols` 做软边界，2 列内淡到 `u_floor`（= LUT 首行 = `styles.BG_CANVAS`），避免整数硬门限的像素跳变。
- **配色交叉淡化**：换配色时新 LUT 上传到纹理 B，`u_lut_mix` 0→1 跑 200 ms，结束后写回 A、mix 归零；中途再换只更新 B 并从当前 mix 继续（A 不动 = 淡入起点）。GL 未初始化时走立即路径。
- **cursor**：`setMouseTracking(True)`，`mouseMoveEvent` 发 `cursor_info(time, freq, dB, px)`；标签透明底 + 保留边框，不遮画布。
- **缩放**：滚轮以光标为中心缩时间轴，Shift+滚轮缩频率轴，双击重置；都经 `_animate_view_to()` 120 ms OutCubic，每帧 `view_changed.emit()` 让坐标轴跟随。
- **HiDPI**：`resizeGL` 用 `devicePixelRatio` 设物理像素 viewport。
- **浮层**：`show_progress()` / `hide_progress()` 经 `_fade_overlay()` 驱动 `QGraphicsOpacityEffect`（150 ms），结束后移除 effect，免常开开销。
- **着色器细节**：3-tap 垂直盒式滤波抗混叠（`n_freqs` 远大于像素高时）。频率刻度用 `u_scale_mode`：0 linear / 1 log / 2 mel / 3 bark（mel 见 backend.md，bark 用 Newton–Raphson 反解）。

## 坐标轴与滑块

- `_YAxisWidget` / `_XAxisWidget` / `_ColorBarWidget`：纯 `QPainter` 绘制，接收 `view_*` 参数跟随缩放；X 轴刻度按整分钟取整；色条渐变条宽 7 px，`-120…0` dB。
- `_PlaybackSlider`：自绘轨道 + 进度填充 + 圆形滑块；hover/拖拽时半径 4→6 px 缓动（`_hover_grow`，120 ms `FloatAnim`）；拖拽实时 seek，播放时自动跟随。

## 播放 — `playback_engine.py`

`PlaybackEngine(QObject)`，`sounddevice.OutputStream`，数据源是 `analyzer.data`（真立体声）。

- **输出通道**：系统默认 / WASAPI 共享 / WASAPI 独占。只列有输出能力的设备；不列 MME / DirectSound / WDM-KS —— `WasapiSettings` 对非 WASAPI host API 必然失败，列出来等于"点了就报错"。枚举与解析在 `backend/output_devices.py`（纯数据层，不 import sounddevice、不开设备，可脱机单测）。
- **构造时不开流**：独占能力只有真开一次流才知道（PortAudio 不报能力）。UI 启动时用 `_ProbeWorker` 在后台线程探一次，结果按通道缓存（`capability()` / `cached_capability()`）。独占会静音其他应用，不能卡 UI 线程。
- **dtype**：独占 `float32 → int32 → int16`，共享只 `float32`。
- **采样率**：独占按文件原生率直接请求（成功 = 直通）；共享必须用设备 mix format 率 → 必然 SRC。
- **直通判定**：`passthrough = actual_sr == source_sr`，不是 == 请求率，否则共享路径会被误报成直通。
- **回退不静默**：独占失败自动回退共享，`StreamInfo.fallback_from` 记原始请求，状态栏显示"回退"。
- **位置**：回调里用帧计数器，UI 查询走 `stream.time`；位置一律存**秒**，换通道按新采样率折帧，不丢位置。
- **换通道**：先关流再开流，保住播放位置；`_resample()` 只在 ImportError 时回退 scipy，失败抛 `RuntimeError` —— 静默返回原数组会把未重采样的数据标成设备采样率（变速变调）。
- **量化**：`convert.quantize()`，int32 先限幅（`float64 × 2³¹` + `rint` + `clip`，不限幅则 `1.0×2³¹` 绕回 `INT_MIN`）；24-bit 源 → int32 精确（`v·256`）。
- **持久化**：QSettings 存 `host_api|device_name|mode`（不用 index —— 机器相关且拔插会重排），找不到回退系统默认。

## 输出通道 UI（`main_window.py`）

- `QToolButton(InstantPopup)` + `QMenu`，按钮固定 220×32（`_OUTPUT_BTN_W` × `BTN_H`）：文案变短也不能缩，宽度跳会顶开后面的控件。
- 菜单按协议 `addSection()` 分组；行文案 `协议 模式 — 设备名`（协议在行内，扫一眼能分清系统 vs WASAPI），系统行附注它实际走的 host API。
- 按钮只写 `模式 · 设备名`（协议已在表头和状态栏），模式放最前，缩字先吃设备名，"独占"标记不会被缩掉；回退时写 `共享（回退）`。
- 缩字用 `QFontMetrics.horizontalAdvance` 逐字符试（`_fit_text`），菜单行预算 = `_OUTPUT_MENU_W − _OUTPUT_MENU_PAD`（340 − 36）。
- 样式表里的 `font-size` 不进 `fontMetrics()`：按钮 / 菜单 / 状态栏一律显式 `QFont.setPixelSize`，否则缩字估算和渲染不一致。
- `QMenu` 不在全局样式表里，悬停高亮靠 `_output_menu_qss()`（`QMenu::item:selected` 用 `BG_RAISED`）；当前行用文本前缀 `✓ `（stylesheet 下 `QMenu::indicator` 不画勾）；探过且 `ok=False` 的条目置灰并在行首标 `(不可用)`。
- 状态栏 `addPermanentWidget(_output_label)`，与左侧文件信息分开；宽度不够时切到 `status_text(full=False)`（只留协议 + 独占标记），不做逐字符 elide —— 否则"独占"会被缩到中间丢掉，且结果随字体/DPI 变。
- 当前生效通道以 `playback.info` 为准（回退时 ≠ 用户点的那条）。

## worker 生命周期

所有 worker 都在 `workers.py` 里，经 `_start_worker(worker, owner)` 启动：

- wrapper 钉在模块级 `_RUNNING_WORKERS` 直到 `finished`；窗口 `destroyed` 时 `_shutdown_worker` 中断 + `wait(2000)`。
- 为什么：wrapper 被 GC 时线程还在跑 → sip 析构运行中的 QThread = UB → 原生崩溃。CI 上表现为 `Windows fatal exception: access violation`，栈顶落在 `app.processEvents()`（GC 由事件循环里的分配触发，所以看着不像 GC）。
- `tests/test_worker_lifetime.py` 钉这个时序（慢 preload worker + 强制 GC + 断言线程被收尾）。
- 信号**不要**命名 `finished` / `result` 这类与 QThread 或 Qt 内建重名的名字。
- worker 上的自定义信号**不要**叫 `finished` —— 会遮蔽 `QThread.finished`，回收 lambda 收错参数、僵尸 worker 永不释放（还滞留着整份解码音频）。

## 动画 — `anim.py`

`FloatAnim(QVariantAnimation)`：`start_from(v0, v1)` 重启，`updateCurrentValue` → `on_tick`、`finished` → 末帧精确落地后 `on_finish`。

- 复用同一动画对象时必须 `rebind(on_tick=..., on_finish=...)`：闭包若捕获了新 effect / 新 start 元组，不重绑就会用旧闭包跑。
- `updateCurrentValue` 内 `except RuntimeError → stop()`：widget 在动画中途被销毁时安全停表。
- 动画对象挂在 widget 属性上（GC 安全）。时长：缩放 120 ms / LUT 淡化 200 ms / 浮层 150 ms / 滑块 hover 120 ms / 元数据错峰 140 ms。

## 无边框窗口与图标

- **拖拽 / 缩放全部自绘**（`FramelessInteractor`）：边缘判定（`edges_at`）、光标形态（`cursor_for`）、`setGeometry` 都由自己算。不要改回 `startSystemResize()` —— `FramelessWindowHint` 在 Windows 上落地成 `WS_POPUP`，没有 `WS_THICKFRAME`，系统既不画尺寸光标也不接 `SC_SIZE`，那个调用成功但什么都不会发生（表现：拖不动、缩不了、光标不变形）。
- 铺到窗口边缘的控件都要转发按下/移动（`_RootWidget`、`_TitleBarCard`、`_StatusBar`）—— 否则那条边就缩不动。**用子类，不要 `installEventFilter(窗口)`**：PyQt 会为能回调而保住 watcher，窗口 C++ 对象永不析构 → `destroyed` 不触发 → `_shutdown_worker` 失效、线程比窗口活得久（`tests/test_worker_lifetime.py` 会红）。
- 缩放几何用「起点差量」+ `setGeometry`，不要混用 `frameGeometry()` 与 `geometry()`；拖左/上边时对边要贴着原边界（被 `minimumSize` 钳住也一样）。
- **工具栏紧凑模式**：卡片可用宽（`min(自身, 父容器)`，不能用自身宽 —— 溢出时 Qt 会把卡片撑到自身最小宽度，这个"假宽"会让阈值判定振荡到死循环）低于 `COMPACT_ENTER` 就隐藏字段名标签与分隔线、下拉收窄；高于 `COMPACT_LEAVE` 恢复。阈值是静态常量，**不要运行时自校准**：那需要在 `resizeEvent` 里读 `minimumSizeHint()`，而 Qt 在布局激活中调它是原地死锁（`show()` 永不返回）。
- `MIN_WINDOW_W = 1112` 是紧凑模式的实测地板（`tests/test_window_chrome.py` 断言「缩得到且工具栏不溢出」）。显式 `setMinimumSize` 会覆盖布局的 `minimumSizeHint`（后者约 1332），所以这个数字必须实测，不能拍脑袋。
- 窗口控制按钮（—/□/×）在 toolbar 尾部；Win11 圆角经 ctypes `DwmSetWindowAttribute`（`showEvent`，失败静默回退）。
- 快捷键：Ctrl+O 打开、Space 播放/暂停（焦点在按钮/下拉框时跳过）、Ctrl+S 保存 PNG；tooltip 带提示。
- `icons.py`：内联 SVG 模板 + `render_icon(name, size, color, dpr=1.0)`（QSvgRenderer → QImage 物理像素栅格化 → QPixmap 盖 dpr 戳 → QIcon），HiDPI 下不糊。dpr 取屏幕级 `_icon_dpr()`（widget 未 show 前自身 dpr 不可靠）。
- Logo：`_load_brand_logo()` 读 `assets/logo_mark.png`（透明 S-mark，44 px × dpr），缺失时回退 `assets/logo.png` → 纯文本 "Spectra"；frozen / 开发双路径查找。

## i18n 与样式

- `lang.t("中文", "English")` 是唯一翻译入口；`on_lang_change(cb)` 用 `weakref.WeakMethod` 注册，`toggle_lang()` 清理失效弱引用，返回 `unsubscribe()`。
- `MetadataPanel` 存 `_section_labels` / `_info_rows` / `_tag_rows` / `_analysis_rows` 引用列表，`_retranslate_with_data` 直接遍历这些列表，不遍历布局树。
- `styles.py` 是颜色/字号/圆角的 token 单一来源（`BG_BASE`、`BG_SURFACE`、`TEXT_PRI`、`ACCENT`、`BG_CANVAS`、`SIDE`、`CORNER_*`、`FS_*`）；QSS 就地格式化这些 token，不写死颜色。

## 测试约定

`tests/test_main_window.py` 不 `show()` 窗口（避开 offscreen 平台的 GL paint 抖动），靠直接调 slot 驱动；`_ProbeWorker` 在测试里换成同步替身。UI 测试统一 `QT_QPA_PLATFORM=offscreen`。
