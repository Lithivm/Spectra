"""Toolbar construction — brand, controls, window buttons, status bar.

Extracted from main_window.py as a mixin: these methods build widgets and wire
them to slots, but own no state of their own (they only assign attributes the
window later reads). The attribute contract is the ``self._*`` names set here.

Control heights come from ``styles.BTN_H``; icons from ``icons``; all copy goes
through ``lang.t``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QFont, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QStatusBar,
    QToolButton, QWidget,
)

from spectra.backend.palette import PALETTE
from spectra.frontend.icons import icon_dpr, render_icon
from spectra.frontend.styles import (
    ACCENT, ACCENT_RED, BG_BASE, BG_RAISED, BG_SURFACE, BORDER_MID, BORDER_SUB, BTN_H,
    CORNER_SM, CORNER_LG, FS_MD, FS_SM, TEXT_DIM, TEXT_PRI,
)
from spectra.frontend.window_chrome import _TitleBarCard, unique_name
from spectra.lang import t


def _toolbar_btn_qss() -> str:
    """Unified toolbar button look — BG_BASE fill, matching the packaged build."""
    return (
        f"QPushButton, QToolButton {{ color: {TEXT_PRI}; background: {BG_BASE};"
        f" border: 1px solid {BORDER_MID}; border-radius: {CORNER_SM}px; }}"
        f" QPushButton:hover, QToolButton:hover {{ border-color: {ACCENT}; }}"
    )
def _output_btn_qss() -> str:
    """输出通道按钮：固定尺寸，悬停/按下有底色反馈（只改描边太弱）。"""
    return (
        f"QToolButton {{ color: {TEXT_PRI}; background: {BG_BASE};"
        f" border: 1px solid {BORDER_MID}; border-radius: {CORNER_SM}px;"
        f" padding: 0 8px; font-size: {FS_MD}px; text-align: left; }}"
        f" QToolButton:hover {{ background: {BG_RAISED}; border-color: {ACCENT}; }}"
        f" QToolButton:pressed {{ background: {BG_SURFACE}; border-color: {ACCENT}; }}"
    )
def _output_menu_qss() -> str:
    """展开列表：悬停高亮（QMenu 不在全局样式表里，得自带）。

    分组表头是 disabled item，所以靠 ``:disabled`` 上色；真正不可用的行
    文字里带「不可用」，不会和表头混淆。
    """
    return (
        f"QMenu {{ background: {BG_SURFACE}; border: 1px solid {BORDER_MID};"
        f" border-radius: {CORNER_SM}px; padding: 4px; font-size: {FS_MD}px; }}"
        f" QMenu::item {{ color: {TEXT_PRI}; background: transparent;"
        f" padding: 6px 18px 6px 10px; border-radius: {CORNER_SM}px; }}"
        f" QMenu::item:selected {{ background: {BG_RAISED}; color: {ACCENT}; }}"
        f" QMenu::item:disabled {{ color: {TEXT_DIM}; font-weight: 600; }}"
    )


class ToolbarMixin:
    """Builds the toolbar; see module docstring."""

    def _load_brand_logo(self) -> None:

        """Replace brand text with the transparent S-mark (assets/logo_mark.png).



        Falls back to assets/logo.png, then plain "Spectra" text if the

        asset is missing/unreadable.

        DPR-aware: pixmap physical size = 44 * devicePixelRatio.

        """

        self._brand_label.setText("Spectra")

        pm = QPixmap()

        if hasattr(sys, "frozen"):

            base = Path(getattr(sys, "_MEIPASS", "."))

        else:

            base = Path(__file__).resolve().parent.parent

        for cand in (

            base / "assets" / "logo_mark.png",

            Path("assets") / "logo_mark.png",

            base / "assets" / "logo.png",

            Path("assets") / "logo.png",

        ):

            if not cand.exists():

                continue

            if QPixmap(str(cand)).isNull():

                break

            pm = QPixmap(str(cand))

            break

        if pm.isNull():

            self._logo_ok = False

            return

        dpr = max(self.devicePixelRatio() or 1.0, icon_dpr())

        target = int(round(44 * dpr))

        # Scale in plain device pixels first; stamping dpr beforehand makes

        # scaled() work in logical coordinates and the result comes out wrong.

        pm = pm.scaled(target, target, Qt.AspectRatioMode.KeepAspectRatio,

                       Qt.TransformationMode.SmoothTransformation)

        if dpr != 1.0:

            pm.setDevicePixelRatio(dpr)

        self._brand_label.setPixmap(pm)

        self._logo_ok = True

    def _make_toolbar(self) -> QWidget:

        card = _TitleBarCard()

        name = unique_name("toolbar")

        card.setObjectName(name)

        card.setStyleSheet(f"""

            #{name} {{

                background-color: {BG_SURFACE};

                border: 1px solid {BORDER_SUB};

                border-radius: {CORNER_LG}px;

            }}

        """)

        card.setFixedHeight(64)

        layout = QHBoxLayout(card)

        layout.setContentsMargins(10, 0, 16, 0)

        layout.setSpacing(12)



        self._brand_label = QLabel("Spectra")

        self._brand_label.setStyleSheet(f"""

            color: {TEXT_PRI};

            font-size: 15px;

            font-weight: 700;

            background: transparent;

            border: none;

        """)

        # 品牌区作为标题栏拖拽区（鼠标事件穿透到 _TitleBarCard）

        self._brand_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        layout.addWidget(self._brand_label)



        # Logo — 用 .exe 同款图标 assets/logo.png 替换品牌文字；失败保留文字

        self._load_brand_logo()



        sep0 = QFrame()

        sep0.setFrameShape(QFrame.Shape.VLine)

        sep0.setStyleSheet(f"background: {BORDER_SUB}; border: none; max-width: 1px;")

        sep0.setFixedHeight(20)

        layout.addWidget(sep0)



        self._open_btn = QPushButton(t("打开文件", "Open File"))

        self._open_btn.setFixedHeight(BTN_H)

        self._open_btn.setFixedWidth(100)

        self._open_btn.setStyleSheet(_toolbar_btn_qss())

        self._open_btn.clicked.connect(self._on_open_file)

        layout.addWidget(self._open_btn)



        # 播放标签

        self._play_label = QLabel(t("播放", "Play"))

        self._play_label.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px; background: transparent; border: none;")

        layout.addWidget(self._play_label)



        # Play / Pause

        self._play_btn = QPushButton()

        self._play_btn.setIcon(render_icon("play", 18, dpr=icon_dpr()))

        self._play_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._play_btn.setFixedSize(36, BTN_H)

        self._play_btn.setStyleSheet(_toolbar_btn_qss())

        self._play_btn.clicked.connect(self._on_playback_toggle)

        layout.addWidget(self._play_btn)



        # 输出通道展开列表（分组表头 = 协议，行 = 模式 + 设备名），紧挨播放按钮

        self._output_menu = QMenu(self)

        self._output_menu.setStyleSheet(_output_menu_qss())

        self._output_menu.setMinimumWidth(self._OUTPUT_MENU_W)

        _menu_font = QFont(self._output_menu.font())

        _menu_font.setPixelSize(FS_MD)

        self._output_menu.setFont(_menu_font)

        self._output_btn = QToolButton()

        # 样式表里的 font-size 不进 fontMetrics，所以字体显式设上，缩字估算才和画出来的一致

        _btn_font = QFont(self._output_btn.font())

        _btn_font.setPixelSize(FS_MD)

        self._output_btn.setFont(_btn_font)

        self._output_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        self._output_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)

        self._output_btn.setFixedSize(self._OUTPUT_BTN_W, BTN_H)

        self._output_btn.setStyleSheet(_output_btn_qss())

        self._output_btn.setMenu(self._output_menu)

        layout.addWidget(self._output_btn)



        layout.addStretch()



        self._pal_label = QLabel(t("调色板", "Palette"))

        self._pal_label.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px; background: transparent; border: none;")

        layout.addWidget(self._pal_label)

        self._palette_combo = QComboBox()

        self._palette_combo.addItems(list(PALETTE.keys()))

        self._palette_combo.setCurrentText("spectra")

        self._palette_combo.setFixedHeight(BTN_H)

        self._palette_combo.currentTextChanged.connect(self._on_palette_changed)

        layout.addWidget(self._palette_combo)



        sep1 = QFrame()

        sep1.setFrameShape(QFrame.Shape.VLine)

        sep1.setStyleSheet(f"background: {BORDER_SUB}; border: none; max-width: 1px;")

        sep1.setFixedHeight(20)

        layout.addWidget(sep1)



        self._mode_label = QLabel(t("模式", "Mode"))

        self._mode_label.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px; background: transparent; border: none;")

        layout.addWidget(self._mode_label)

        self._mode_combo = QComboBox()

        self._mode_combo.addItems(["standard", "multi", "reassign"])

        self._mode_combo.setCurrentText("standard")

        self._mode_combo.setFixedHeight(BTN_H)

        self._mode_combo.setFixedWidth(88)

        self._mode_combo.currentTextChanged.connect(self._on_mode_changed)

        layout.addWidget(self._mode_combo)



        sep2 = QFrame()

        sep2.setFrameShape(QFrame.Shape.VLine)

        sep2.setStyleSheet(f"background: {BORDER_SUB}; border: none; max-width: 1px;")

        sep2.setFixedHeight(20)

        layout.addWidget(sep2)



        self._yscale_label = QLabel(t("刻度", "Scale"))

        self._yscale_label.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px; background: transparent; border: none;")

        layout.addWidget(self._yscale_label)

        self._yscale_combo = QComboBox()

        self._yscale_combo.addItems(["log", "mel", "bark", "linear"])

        self._yscale_combo.setCurrentText("linear")

        self._yscale_combo.setFixedHeight(BTN_H)

        self._yscale_combo.currentTextChanged.connect(self._on_yscale_changed)

        layout.addWidget(self._yscale_combo)



        sep3 = QFrame()

        sep3.setFrameShape(QFrame.Shape.VLine)

        sep3.setStyleSheet(f"background: {BORDER_SUB}; border: none; max-width: 1px;")

        sep3.setFixedHeight(20)

        layout.addWidget(sep3)



        self._fft_label = QLabel("FFT")

        self._fft_label.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px; background: transparent; border: none;")

        layout.addWidget(self._fft_label)

        self._fft_combo = QComboBox()

        self._fft_combo.addItems(["256", "512", "1024", "2048", "4096", "8192", "16384"])

        self._fft_combo.setCurrentText("8192")

        self._fft_combo.setFixedHeight(BTN_H)

        self._fft_combo.setFixedWidth(72)

        self._fft_combo.currentTextChanged.connect(self._on_fft_size_changed)

        layout.addWidget(self._fft_combo)



        sep4 = QFrame()

        sep4.setFrameShape(QFrame.Shape.VLine)

        sep4.setStyleSheet(f"background: {BORDER_SUB}; border: none; max-width: 1px;")

        sep4.setFixedHeight(20)

        layout.addWidget(sep4)



        self._save_btn = QPushButton(t("保存PNG", "Save PNG"))

        self._save_btn.setFixedHeight(BTN_H)

        self._save_btn.setStyleSheet(_toolbar_btn_qss())

        self._save_btn.clicked.connect(self._on_save_screenshot)

        layout.addWidget(self._save_btn)



        # language toggle

        self._lang_btn = QPushButton("中/EN")

        self._lang_btn.setFixedHeight(BTN_H)

        self._lang_btn.setMinimumWidth(64)

        self._lang_btn.setStyleSheet(_toolbar_btn_qss())

        self._lang_btn.clicked.connect(self._on_toggle_lang)

        layout.addWidget(self._lang_btn)



        # 窗口控制按钮（frameless 标题栏）— SVG 图标，不依赖字体渲染

        win_btn_qss = (

            f"QPushButton {{ background: {BG_BASE}; border: 1px solid {BORDER_MID};"

            f" border-radius: {CORNER_SM}px; }}"

            f" QPushButton:hover {{ background: {BORDER_SUB}; }}"

        )

        for name, slot in [("minimize", self._on_minimize), ("maximize", self._on_maximize_toggle)]:

            b = QPushButton()

            b.setIcon(render_icon(name, 14, dpr=icon_dpr()))

            b.setIconSize(QSize(14, 14))

            b.setFixedSize(30, BTN_H)

            b.setCursor(Qt.CursorShape.PointingHandCursor)

            b.setStyleSheet(win_btn_qss)

            b.clicked.connect(slot)

            layout.addWidget(b)



        close_btn = QPushButton()

        close_btn.setIcon(render_icon("close", 13, dpr=icon_dpr()))

        close_btn.setIconSize(QSize(13, 13))

        close_btn.setFixedSize(30, BTN_H)

        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        close_btn.setStyleSheet(

            f"QPushButton {{ background: {BG_BASE}; border: 1px solid {BORDER_MID};"

            f" border-radius: {CORNER_SM}px; }}"

            f" QPushButton:hover {{ background: {ACCENT_RED}; }}"

        )

        close_btn.clicked.connect(self.close)

        layout.addWidget(close_btn)



        # 装饰性控件（标签/分隔线）鼠标穿透 → 标题栏拖拽区覆盖整个非交互区域

        for w in (self._play_label, self._pal_label, self._mode_label,

                  self._yscale_label, self._fft_label,

                  sep0, sep1, sep2, sep3, sep4):

            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)



        self._setup_shortcuts_and_tooltips()



        return card

    def _setup_shortcuts_and_tooltips(self) -> None:

        """Keyboard shortcuts + tooltips (frameless window keeps native a11y)."""

        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(self._on_open_file)

        QShortcut(QKeySequence(Qt.Key.Key_Space), self).activated.connect(self._on_space_toggle)

        QShortcut(QKeySequence("Ctrl+S"), self).activated.connect(self._on_save_screenshot)

        self._update_tooltips()

    def _update_tooltips(self) -> None:

        self._open_btn.setToolTip(t("打开文件 (Ctrl+O)", "Open File (Ctrl+O)"))

        self._play_btn.setToolTip(t("播放/暂停 (空格)", "Play / Pause (Space)"))

        self._save_btn.setToolTip(t("保存PNG (Ctrl+S)", "Save PNG (Ctrl+S)"))

    def _on_space_toggle(self) -> None:

        """Space toggles playback unless an interactive control has focus."""

        from PyQt6.QtWidgets import QAbstractButton, QComboBox

        f = self.focusWidget()

        if isinstance(f, (QAbstractButton, QComboBox)):

            return  # let the focused control handle Space itself

        self._on_playback_toggle()

    def _create_statusbar(self) -> None:

        sb = QStatusBar()

        sb.setFixedHeight(24)

        self._zoom_hint = QLabel(

            t("滚轮: 缩放时间  Shift+滚轮: 缩放频率  双击: 重置",

              "Wheel: zoom time  Shift+Wheel: zoom freq  Dbl-click: reset"))

        self._zoom_hint.setStyleSheet(

            f"color: {TEXT_DIM}; font-size: {FS_SM}px; font-family: 'Consolas'; background: transparent;")

        sb.addWidget(self._zoom_hint)

        # 输出通道：专用栏位，和文件信息（_status_label）分开

        self._output_label = QLabel("")

        _label_font = QFont(self._output_label.font())

        _label_font.setFamily("Consolas")

        _label_font.setPixelSize(FS_SM)

        self._output_label.setFont(_label_font)

        self._output_label.setStyleSheet(

            f"color: {TEXT_DIM}; font-size: {FS_SM}px; font-family: 'Consolas'; background: transparent;")

        sb.addPermanentWidget(self._output_label)

        self._status_label = QLabel(t("就绪", "Ready"))

        self._status_label.setStyleSheet(

            f"color: {TEXT_DIM}; font-size: {FS_SM}px; font-family: 'Consolas'; background: transparent;")

        sb.addPermanentWidget(self._status_label)

        self.setStatusBar(sb)
