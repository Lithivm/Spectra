"""SpectrogramWidget — iZotope RX-style deep-background spectrogram.

Key features:
- -90 dB noise floor → deep black background
- -30 dB knee → only musical signals light up
- 75% overlap + Gamma 1.0 → smooth texture, curve-driven shaping
- Cubic interpolation on low frequencies → eliminates mosaic
- QImage-based blit rendering → single-pass, no per-pixel drawRect
"""

import os
import sys
import numpy as np
from PyQt6.QtWidgets import QLabel, QGraphicsOpacityEffect
from PyQt6.QtGui import QPainter, QColor, QPen
from PyQt6.QtCore import Qt, QRectF, pyqtSignal
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from OpenGL.GL import *
from spectra.lang import t
from spectra.frontend.styles import (  # noqa: F401  (光谱侧仍用部分 token)
    FONT_FAMILY, FS_XS, FS_SM, FS_LG, SIDE,
    AXIS_TICK, AXIS_TEXT, COLORBAR_BORDER, CUTOFF_LINE, CURSOR_LINE,
    OVERLAY_BG, TEXT_SEC, CORNER_MD,
)
from spectra.backend.palette import build_lut_np, is_spectra, get_curve_params
from spectra.backend import scales
from spectra.frontend import view_state
from spectra.frontend.anim import FloatAnim


def _load_shader(name: str) -> str:
    """Load a GLSL shader source file, with PyInstaller support."""
    # Try relative to this file's directory first (dev and --onedir)
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "shaders", name)
    if not os.path.exists(path):
        # PyInstaller --onefile: look under sys._MEIPASS
        base2 = os.path.join(sys._MEIPASS, "spectra", "frontend", "shaders")
        path = os.path.join(base2, name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


_lut_cache: dict[str, list[QColor]] = {}


def build_lut(palette_name: str = "spectra") -> list[QColor]:
    """Precompute 256-entry QColor LUT. Wraps build_lut_np with QColor cache."""
    cached = _lut_cache.get(palette_name)
    if cached is not None:
        return cached

    arr = build_lut_np(palette_name)
    lut = [QColor(int(r), int(g), int(b), int(a)) for r, g, b, a in arr]
    _lut_cache[palette_name] = lut
    return lut


# ══════════════════════════════════════════════════════════════════════
# Axis / colorbar widgets — painted alongside the GL spectrogram
# ══════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════
# SpectrogramGLWidget — GPU-accelerated spectrogram via QOpenGLWidget
# ══════════════════════════════════════════════════════════════════════

class SpectrogramGLWidget(QOpenGLWidget):
    """OpenGL spectrogram renderer.

    The raw STFT dB matrix is uploaded as a GL_R32F 2-D texture.
    Y-axis log/linear mapping, brightness normalisation, and colormap
    lookup all run in a GLSL fragment shader — no CPU preprocessing
    after initial upload.
    """

    cursor_info = pyqtSignal(float, float, float, int)  # time, freq, db, pixel_x
    cursor_left = pyqtSignal()
    view_changed = pyqtSignal()  # zoom changed, axes need update

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._floor_np = np.zeros(3, dtype=np.float32)
        self._data: np.ndarray | None = None       # (n_freqs, n_frames) float32 dB
        self._tex_id: int | None = None
        self._gl_program: int | None = None
        self._vao: int | None = None
        self._palette_name = "spectra"
        self._lut_tex_id: int | None = None
        self._lut_np: np.ndarray = np.zeros((256, 4), dtype=np.uint8)
        _cp = get_curve_params("spectra")
        self._curve_power: float = _cp["power"]
        self._curve_lo: float = _cp["lo"]
        self._curve_span: float = _cp["span"]
        self._vmin = -120.0
        self._vmax = 0.0
        self._yscale_mode = "linear"
        self._freq_min = 20.0
        self._freq_max = 22050.0
        self._needs_upload = False
        self.frequencies = None
        self.duration = 0.0

        # ── Loading overlay — QLabel avoids QPainter text on FBO ───
        self._progress_label = QLabel(self)
        self._progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._progress_label.setFixedSize(200, 50)
        self._progress_label.setStyleSheet(
            f"QLabel {{"
            f"  background: {OVERLAY_BG};"
            f"  border-radius: {CORNER_MD}px;"
            f"  color: {TEXT_SEC};"
            f"  font-size: {FS_LG}px;"
            f"  font-weight: 600;"
            f"}}"
        )
        self._progress_label.setVisible(False)

        # ── Cutoff annotation ─────────────────────────────────────
        self._cutoff_hz: float | None = None
        self._show_cutoff = True

        # ── Cursor hover ──────────────────────────────────────────
        self._cursor_x: int = -1  # pixel x, -1 = hidden
        self._mouse_inside: bool = False

        # ── View window (zoom) ────────────────────────────────────
        self._view_t0 = 0.0   # fraction of duration
        self._view_t1 = 1.0
        self._view_f0 = 0.0   # fraction of freq range
        self._view_f1 = 1.0

        # ── Streaming state ────────────────────────────────────────
        self._is_streaming = False
        self._stream_total = 0
        self._stream_filled = 0
        self._stream_needs_realloc = False
        self._pending_blocks: list[tuple[int, np.ndarray]] = []
        self._lut_needs_upload = False

        # ── Phase 4 animations ────────────────────────────────────
        self._zoom_anim: FloatAnim | None = None
        self._lut_tex_b: int | None = None
        self._lut_b_np: np.ndarray | None = None
        self._lut_b_needs_upload = False
        self._lut_mix = 0.0
        self._lut_anim: FloatAnim | None = None
        self._overlay_anim: FloatAnim | None = None

        self._rebuild_lut()

    # ── Public API ──────────────────────────────────────────────────

    def set_data(self, data: np.ndarray) -> None:
        """Receive (n_freqs, n_frames) float32 dB matrix."""
        self._data = data.astype(np.float32)
        self._stream_total = data.shape[1]
        self._stream_filled = data.shape[1]
        self._is_streaming = False
        self._vmin = -120.0
        self._vmax = 0.0
        self._needs_upload = True
        self.update()

    def set_audio(self, data: dict) -> None:
        db = data.get('spectrogram', None)
        if db is not None and db.size > 0:
            self.frequencies = data.get('fft_freqs', None)
            self.duration = data.get('duration', 0.0)
            self.start_time = data.get('start_time', 0.0)
            freqs = data.get('fft_freqs', None)
            if freqs is not None and len(freqs) > 0:
                self._freq_min = float(freqs[0])
                self._freq_max = float(freqs[-1])
            self.set_data(db)

    def begin_stream(self, n_freqs: int, total_cols: int,
                     freqs: np.ndarray, duration: float) -> None:
        """Start streaming mode — pre-allocate texture, show axes."""
        self._is_streaming = True
        self._stream_total = total_cols
        self._stream_filled = 0
        self._stream_needs_realloc = True
        self._pending_blocks.clear()
        self.frequencies = freqs
        self.duration = duration
        self._freq_min = float(freqs[0]) if len(freqs) > 0 else 20.0
        self._freq_max = float(freqs[-1]) if len(freqs) > 0 else 22050.0
        self._data = None
        self._needs_upload = False
        self.update()

    def push_block(self, start_col: int, block_db: np.ndarray) -> None:
        """Enqueue a block of columns for the next paintGL pass."""
        self._pending_blocks.append((start_col, block_db))
        self.update()

    def end_stream(self, full_db: np.ndarray) -> None:
        """Finish streaming — hold the complete matrix for resize repaints."""
        self._data = np.ascontiguousarray(full_db, dtype=np.float32)
        self._stream_filled = full_db.shape[1]
        self._is_streaming = False
        self.update()

    def set_palette(self, name: str) -> None:
        self._palette_name = name
        cp = get_curve_params(name)
        self._curve_power = cp["power"]
        self._curve_lo = cp["lo"]
        self._curve_span = cp["span"]
        new_np = np.ascontiguousarray(build_lut_np(name)[:, :4])
        # 平底同步：floor 跟 LUT 走（首行 RGB，0-1 float）
        self._floor_np = new_np[0][:3].astype(np.float32) / 255.0
        if self._gl_program is None or self._lut_tex_id is None:
            # GL 未初始化 — 走首次上传路径
            self._lut_np = new_np
            self._lut_needs_upload = True
        else:
            # 交叉淡化：A 保持起点，B 装目标；完成后回写 A
            self._lut_b_np = new_np
            self._lut_b_needs_upload = True
            self._start_lut_fade()
        self.update()

    def _start_lut_fade(self) -> None:
        """LUT 交叉淡化 200ms（u_lut_mix 0→1）；中途换配色则从当前 mix 继续。"""
        def tick(v):
            self._lut_mix = v
            self.update()

        def finish():
            # 淡入完成：A := 目标 LUT，mix 归零（下次淡化从 A 重新出发）
            self._lut_np = self._lut_b_np
            self._lut_needs_upload = True
            self._lut_mix = 0.0
            self.update()

        if self._lut_anim is None:
            self._lut_anim = FloatAnim(200)
        self._lut_anim.rebind(on_tick=tick, on_finish=finish)
        self._lut_anim.start_from(self._lut_mix, 1.0)

    @property
    def use_brightness_curve(self) -> bool:
        """Whether the current palette uses a brightness curve."""
        return is_spectra(self._palette_name)

    def get_curve_params(self) -> tuple[bool, float, float, float]:
        """Return (use_curve, power, lo, span) for colorbar sync."""
        return (self.use_brightness_curve, self._curve_power, self._curve_lo, self._curve_span)

    def _on_yscale_changed(self, scale: str) -> None:
        self._yscale_mode = scale
        self.update()

    def get_figure(self):
        return None

    # ── Cutoff line ───────────────────────────────────────────────────

    def set_cutoff_line(self, hz: float | None) -> None:
        self._cutoff_hz = hz
        self.update()

    # ── LUT ─────────────────────────────────────────────────────────

    # ── Progress bar ────────────────────────────────────────────────────

    def show_progress(self, _pct: float = 0.0) -> None:
        """Show the loading overlay."""
        self._progress_label.setText(t("加载中…", "Loading…"))
        self._reposition_progress_label()
        if not self._progress_label.isVisible():
            self._progress_label.setVisible(True)
            self._fade_overlay(1.0)

    def hide_progress(self) -> None:
        """Hide the loading overlay."""
        if self._progress_label.isVisible():
            self._fade_overlay(0.0)

    def _fade_overlay(self, target: float) -> None:
        """加载浮层淡入/淡出（150ms）；完成后移除 QGraphicsOpacityEffect 免常开开销。"""
        label = self._progress_label
        eff = label.graphicsEffect()
        if not isinstance(eff, QGraphicsOpacityEffect):
            # 新建效果只可能发生在淡入场景（淡出时浮层必已可见、效果已在）
            eff = QGraphicsOpacityEffect(label)
            eff.setOpacity(0.0)
            label.setGraphicsEffect(eff)
        cur = eff.opacity() / 255.0

        def tick(v):
            eff.setOpacity((cur + (target - cur) * v) * 255.0)

        def finish():
            if target == 0.0:
                label.setVisible(False)
            label.setGraphicsEffect(None)

        if self._overlay_anim is None:
            self._overlay_anim = FloatAnim(150)
        self._overlay_anim.rebind(on_tick=tick, on_finish=finish)
        self._overlay_anim.start_from(0.0, 1.0)

    def _reposition_progress_label(self) -> None:
        w, h = self.width(), self.height()
        lw, lh = 200, 50
        self._progress_label.move((w - lw) // 2, (h - lh) // 2)

    def _paint_cutoff_overlay(self, painter: QPainter) -> None:
        if self._cutoff_hz is None or self._cutoff_hz <= 0:
            return
        if not hasattr(self, '_freq_min') or not hasattr(self, '_freq_max'):
            return
        f_min, f_max = self._freq_min, self._freq_max
        if f_min <= 0 or f_max <= f_min:
            return

        cutoff = self._cutoff_hz
        if self._yscale_mode == "log":
            f_min_safe = max(f_min, 1.0)
            frac = (np.log10(max(cutoff, 1.0)) - np.log10(f_min_safe)) / (
                np.log10(f_max) - np.log10(f_min_safe))
        elif self._yscale_mode == "mel":
            frac = scales.mel_frac(max(cutoff, 1.0), f_min, f_max)
        else:
            frac = (cutoff - f_min) / (f_max - f_min) if f_max > f_min else 0.5

        frac = max(0.0, min(1.0, frac))
        # Match paintGL insets: 2px margins
        ml, mr = 2, 2
        y = int(self.height() * (1.0 - frac))

        color = QColor(CUTOFF_LINE)
        pen = QPen(color)
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setWidth(1)
        painter.setPen(pen)
        painter.drawLine(ml, y, self.width() - mr - 1, y)

        font = QFont(FONT_FAMILY)
        font.setPixelSize(FS_SM)
        painter.setFont(font)
        painter.setPen(color)
        label = f"Cutoff: {cutoff / 1000:.1f} kHz"
        painter.drawText(
            QRectF(ml + 4, y - 14, 140, 14),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            label,
        )

    def _rebuild_lut(self) -> None:
        lut_np = build_lut_np(self._palette_name)
        self._lut_np = np.ascontiguousarray(lut_np[:, :4])
        # 平底同步：floor = LUT 首行 RGB（spectra → BG_CANVAS；标准配色 → 各自信色底）
        self._floor_np = lut_np[0][:3].astype(np.float32) / 255.0

    # ── OpenGL lifecycle ────────────────────────────────────────────

    def _cleanup_gl(self, *, need_context: bool = True) -> None:
        """Release GL resources.

        Args:
            need_context: If True, call makeCurrent/doneCurrent around the
                cleanup.  Set to False when called from initializeGL() where
                Qt already provides a current context.
        """
        has_any = (self._tex_id is not None or self._lut_tex_id is not None
                   or self._lut_tex_b is not None
                   or self._gl_program is not None or self._vao is not None)
        if not has_any:
            return
        if not self.isValid():
            return
        if need_context:
            self.makeCurrent()
        try:
            if self._tex_id is not None:
                glDeleteTextures([self._tex_id])
                self._tex_id = None
            if self._lut_tex_id is not None:
                glDeleteTextures([self._lut_tex_id])
                self._lut_tex_id = None
            if self._lut_tex_b is not None:
                glDeleteTextures([self._lut_tex_b])
                self._lut_tex_b = None
            if self._gl_program is not None:
                glDeleteProgram(self._gl_program)
                self._gl_program = None
            if self._vao is not None:
                from OpenGL.GL import glDeleteVertexArrays
                glDeleteVertexArrays(1, [self._vao])
                self._vao = None
        finally:
            if need_context:
                self.doneCurrent()

    def initializeGL(self) -> None:
        # Clean up old resources if context was recreated
        self._cleanup_gl(need_context=False)
        glClearColor(*self._floor_np.tolist(), 1.0)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

        vert_src = _load_shader("spectrogram.vert")
        frag_src = _load_shader("spectrogram.frag")

        def _compile_shader(src: str, shader_type: int) -> int:
            s = glCreateShader(shader_type)
            glShaderSource(s, src)
            glCompileShader(s)
            if not glGetShaderiv(s, GL_COMPILE_STATUS):
                err = glGetShaderInfoLog(s).decode(errors='replace')
                raise RuntimeError(f"Shader compile error: {err}")
            return s

        vert = _compile_shader(vert_src, GL_VERTEX_SHADER)
        frag = _compile_shader(frag_src, GL_FRAGMENT_SHADER)

        self._gl_program = glCreateProgram()
        glAttachShader(self._gl_program, vert)
        glAttachShader(self._gl_program, frag)
        glLinkProgram(self._gl_program)
        if not glGetProgramiv(self._gl_program, GL_LINK_STATUS):
            err = glGetProgramInfoLog(self._gl_program).decode(errors='replace')
            raise RuntimeError(f"Shader link error: {err}")
        glDeleteShader(vert)
        glDeleteShader(frag)

        self._u_spec      = glGetUniformLocation(self._gl_program, "u_spec")
        self._u_colormap  = glGetUniformLocation(self._gl_program, "u_colormap")
        self._u_vmin      = glGetUniformLocation(self._gl_program, "u_vmin")
        self._u_vmax      = glGetUniformLocation(self._gl_program, "u_vmax")
        self._u_scale_mode = glGetUniformLocation(self._gl_program, "u_scale_mode")
        self._u_f_min        = glGetUniformLocation(self._gl_program, "u_f_min")
        self._u_f_max        = glGetUniformLocation(self._gl_program, "u_f_max")
        self._u_filled_cols  = glGetUniformLocation(self._gl_program, "u_filled_cols")
        self._u_total_cols   = glGetUniformLocation(self._gl_program, "u_total_cols")
        self._u_n_freqs      = glGetUniformLocation(self._gl_program, "u_n_freqs")
        self._u_t_start      = glGetUniformLocation(self._gl_program, "u_t_start")
        self._u_t_end        = glGetUniformLocation(self._gl_program, "u_t_end")
        self._u_fview_min    = glGetUniformLocation(self._gl_program, "u_fview_min")
        self._u_fview_max    = glGetUniformLocation(self._gl_program, "u_fview_max")
        self._u_curve_power  = glGetUniformLocation(self._gl_program, "u_curve_power")
        self._u_curve_lo     = glGetUniformLocation(self._gl_program, "u_curve_lo")
        self._u_curve_span   = glGetUniformLocation(self._gl_program, "u_curve_span")
        self._u_floor        = glGetUniformLocation(self._gl_program, "u_floor")
        self._u_colormap2    = glGetUniformLocation(self._gl_program, "u_colormap2")
        self._u_lut_mix      = glGetUniformLocation(self._gl_program, "u_lut_mix")

        self._vao = glGenVertexArrays(1)

        self._tex_id = glGenTextures(1)
        self._lut_tex_id = glGenTextures(1)
        self._lut_tex_b = glGenTextures(1)

        self._upload_lut()
        # B 纹理初始与 A 相同（shader 始终采样两侧，mix=0 时只显示 A）
        self._upload_lut_texture(self._lut_tex_b, self._lut_np)
        if self._data is not None:
            self._upload_texture()

    def closeEvent(self, event) -> None:
        self._cleanup_gl()
        super().closeEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        # Only create QPainter when there's an overlay to draw —
        # avoids unnecessary OpenGL framebuffer resolves that cause flicker.
        has_overlay = (
            (self._show_cutoff and self._cutoff_hz is not None and self._cutoff_hz > 0)
            or self._cursor_x >= 0
        )
        if not has_overlay:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._show_cutoff and self._cutoff_hz is not None and self._cutoff_hz > 0:
            self._paint_cutoff_overlay(painter)
        self._paint_cursor(painter)
        painter.end()

    def _paint_cursor(self, painter: QPainter) -> None:
        if self._cursor_x < 0:
            return
        pen = QPen(QColor(CURSOR_LINE), 1, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(self._cursor_x, 0, self._cursor_x, self.height())

    # ── Cursor info mapping ────────────────────────────────────────

    def _pixel_to_freq(self, pixel_y: float) -> float:
        """Map a pixel y-coordinate to frequency (Hz) using current y-scale and view window."""
        return view_state.pixel_to_freq(
            pixel_y, self.height(), self._view_f0, self._view_f1,
            self._freq_min, self._freq_max, self._yscale_mode, self.frequencies)

    def _get_cursor_db(self, time_s: float, freq_hz: float) -> float:
        """Sample the dB matrix at a given time/frequency coordinate."""
        return view_state.sample_db(self._data, self.frequencies, self.duration,
                                    time_s, freq_hz, self._freq_max)

    def _px_to_time(self, px: float) -> float:
        """Map pixel x to absolute time (seconds) through view window."""
        return view_state.px_to_time(px, self.width(), self.duration,
                                     self._view_t0, self._view_t1)

    def _time_to_px(self, secs: float) -> int:
        """Map absolute time (seconds) to pixel x through view window."""
        return view_state.time_to_px(secs, self.width(), self.duration,
                                     self._view_t0, self._view_t1)

    def update_playback_cursor(self, time_s: float) -> None:
        """Update cursor line to follow playback position.

        Called from main_window's playback tick.  Only acts when the mouse
        is *not* inside the spectrogram so it never overrides hover tracking.
        """
        if self._mouse_inside or self.duration <= 0:
            return
        px = self._time_to_px(time_s)
        if 0 <= px <= self.width():
            self._cursor_x = px
            self.update()

    def stop_playback_cursor(self) -> bool:
        """Hide the cursor line if the mouse is not inside the spectrogram.

        Returns True if the cursor was hidden (caller should update UI accordingly).
        """
        if not self._mouse_inside:
            self._cursor_x = -1
            self.update()
            return True
        return False

    def mousePressEvent(self, event) -> None:
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        # Track cursor position and emit coordinate info
        if self.duration > 0 and self.frequencies is not None:
            pos = event.position()
            px = int(pos.x())
            self._cursor_x = px
            secs = self._px_to_time(px)
            freq = self._pixel_to_freq(pos.y())
            db = self._get_cursor_db(secs, freq)
            self.cursor_info.emit(secs, freq, db, px)
            self.update()
        super().mouseMoveEvent(event)

    def enterEvent(self, event) -> None:
        self._mouse_inside = True
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._mouse_inside = False
        self._cursor_x = -1
        self.update()
        self.cursor_left.emit()
        super().leaveEvent(event)

    # ── Zoom ───────────────────────────────────────────────────────

    def wheelEvent(self, event) -> None:
        if self.duration <= 0 or self.frequencies is None:
            return super().wheelEvent(event)

        delta = event.angleDelta().y()
        if delta == 0:
            return

        pos = event.position()
        # Cursor position as fraction [0,1] within current view
        fx = pos.x() / self.width()
        fy = 1.0 - pos.y() / self.height()  # GL convention: bottom=0

        factor = view_state.wheel_steps_to_factor(delta)   # <1 = zoom in, >1 = zoom out

        start = (self._view_t0, self._view_t1, self._view_f0, self._view_f1)
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)

        if shift:
            # Zoom frequency axis only（以光标所在的频率为锚点）
            self._view_f0, self._view_f1 = view_state.zoom_range(
                self._view_f0, self._view_f1, factor, fy, view_state.MIN_F_RANGE)
        else:
            # Zoom time axis only（以光标所在时间为锚点）
            self._view_t0, self._view_t1 = view_state.zoom_range(
                self._view_t0, self._view_t1, factor, fx, view_state.MIN_T_RANGE)

        self._clamp_view()
        self._animate_view_to(start)

    def _animate_view_to(self, start: tuple[float, float, float, float]) -> None:
        """视图窗口缓动到当前目标值（120ms OutCubic）；中途滚轮则从当前显示值重新出发。"""
        st0, st1, sf0, sf1 = start
        t0, t1, f0, f1 = self._view_t0, self._view_t1, self._view_f0, self._view_f1

        def tick(v):
            self._view_t0 = st0 + (t0 - st0) * v
            self._view_t1 = st1 + (t1 - st1) * v
            self._view_f0 = sf0 + (f0 - sf0) * v
            self._view_f1 = sf1 + (f1 - sf1) * v
            self.update()
            self.view_changed.emit()

        def finish():
            # 末帧精确落在目标值（防浮点漂移）
            self._view_t0, self._view_t1 = t0, t1
            self._view_f0, self._view_f1 = f0, f1
            self.update()

        if self._zoom_anim is None:
            self._zoom_anim = FloatAnim(120)
        self._zoom_anim.rebind(on_tick=tick, on_finish=finish)
        self._zoom_anim.start_from(0.0, 1.0)

    def mouseDoubleClickEvent(self, event) -> None:
        """Reset to full view."""
        start = (self._view_t0, self._view_t1, self._view_f0, self._view_f1)
        self._view_t0, self._view_t1 = 0.0, 1.0
        self._view_f0, self._view_f1 = 0.0, 1.0
        self._animate_view_to(start)
        super().mouseDoubleClickEvent(event)

    def _clamp_view(self) -> None:
        """Keep view within bounds and enforce minimum zoom."""
        (self._view_t0, self._view_t1,
         self._view_f0, self._view_f1) = view_state.clamp_view(
            self._view_t0, self._view_t1, self._view_f0, self._view_f1)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reposition_progress_label()

    def resizeGL(self, w: int, h: int) -> None:
        ratio = self.devicePixelRatio()
        glViewport(0, 0, int(w * ratio), int(h * ratio))

    def paintGL(self) -> None:
        w = int(self.width() * self.devicePixelRatio())
        h = int(self.height() * self.devicePixelRatio())

        # ── Streaming: allocate noise-floor texture on first frame ──
        if self._stream_needs_realloc and self._is_streaming:
            n_freqs = len(self.frequencies) if self.frequencies is not None else 1025
            total_cols = self._stream_total
            blank = np.full((n_freqs, total_cols), -120.0, dtype=np.float32)
            glBindTexture(GL_TEXTURE_2D, self._tex_id)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F,
                         total_cols, n_freqs, 0,
                         GL_RED, GL_FLOAT, blank)
            self._data = blank
            self._stream_needs_realloc = False
            glBindTexture(GL_TEXTURE_2D, 0)

        # ── Non-streaming: legacy upload ──
        if self._needs_upload and self._data is not None and not self._is_streaming:
            self._upload_texture()
            self._needs_upload = False

        # ── Deferred LUT upload (palette changed) ──
        if self._lut_needs_upload:
            self._upload_lut()
            self._lut_needs_upload = False
        if self._lut_b_needs_upload and self._lut_tex_b is not None:
            self._upload_lut_texture(self._lut_tex_b, self._lut_b_np)
            self._lut_b_needs_upload = False

        # ── Drain pending streaming blocks ──
        if self._pending_blocks:
            glBindTexture(GL_TEXTURE_2D, self._tex_id)
            max_filled = self._stream_filled
            for c0, blk in self._pending_blocks:
                blk = np.ascontiguousarray(blk, dtype=np.float32)
                n_freqs, bw = blk.shape
                glTexSubImage2D(GL_TEXTURE_2D, 0, c0, 0, bw, n_freqs,
                               GL_RED, GL_FLOAT, blk)
                max_filled = max(max_filled, c0 + bw)
            self._stream_filled = max_filled
            self._pending_blocks.clear()
            glBindTexture(GL_TEXTURE_2D, 0)

        # Minimal inset — axes are now separate widgets
        ml, mr, mt, mb = 2, 2, 2, 2
        rw = max(w - ml - mr, 1)
        rh = max(h - mt - mb, 1)

        glViewport(0, 0, w, h)
        glDisable(GL_SCISSOR_TEST)
        glClearColor(*self._floor_np.tolist(), 1.0)
        glClear(GL_COLOR_BUFFER_BIT)
        glEnable(GL_SCISSOR_TEST)
        glScissor(ml, mb, rw, rh)
        if self._data is None:
            glDisable(GL_SCISSOR_TEST)
            return

        glUseProgram(self._gl_program)

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self._tex_id)
        glUniform1i(self._u_spec, 0)

        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, self._lut_tex_id)
        glUniform1i(self._u_colormap, 1)

        glActiveTexture(GL_TEXTURE2)
        _tex_b = self._lut_tex_b if self._lut_tex_b is not None else self._lut_tex_id
        glBindTexture(GL_TEXTURE_2D, _tex_b)
        glUniform1i(self._u_colormap2, 2)
        glUniform1f(self._u_lut_mix, self._lut_mix)

        glUniform1f(self._u_vmin, self._vmin)
        glUniform1f(self._u_vmax, self._vmax)
        _scale_map = {"linear": 0, "log": 1, "mel": 2, "bark": 3}
        glUniform1i(self._u_scale_mode, _scale_map.get(self._yscale_mode, 0))
        glUniform1f(self._u_f_min, self._freq_min)
        glUniform1f(self._u_f_max, self._freq_max)
        glUniform1i(self._u_filled_cols, self._stream_filled)
        glUniform1i(self._u_total_cols, self._stream_total)
        glUniform1f(self._u_n_freqs, float(self._data.shape[0]) if self._data is not None else 1025.0)
        glUniform1f(self._u_t_start, self._view_t0)
        glUniform1f(self._u_t_end, self._view_t1)
        glUniform1f(self._u_fview_min, self._view_f0)
        glUniform1f(self._u_fview_max, self._view_f1)
        glUniform1f(self._u_curve_power, self._curve_power)
        glUniform1f(self._u_curve_lo, self._curve_lo)
        glUniform1f(self._u_curve_span, self._curve_span)
        glUniform3f(self._u_floor, *self._floor_np.tolist())

        glBindVertexArray(self._vao)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        glBindVertexArray(0)

        glUseProgram(0)
        glDisable(GL_SCISSOR_TEST)

    # ── Texture upload ──────────────────────────────────────────────

    def _upload_texture(self) -> None:
        if self._data is None:
            return
        data = np.ascontiguousarray(self._data, dtype=np.float32)
        n_freqs, n_frames = data.shape

        glBindTexture(GL_TEXTURE_2D, self._tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F,
                     n_frames, n_freqs, 0,
                     GL_RED, GL_FLOAT, data)
        glBindTexture(GL_TEXTURE_2D, 0)

    def _upload_lut_texture(self, tex_id: int, lut_np: np.ndarray) -> None:
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8,
                     256, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                     lut_np.tobytes())
        glBindTexture(GL_TEXTURE_2D, 0)

    def _upload_lut(self) -> None:
        self._upload_lut_texture(self._lut_tex_id, self._lut_np)
