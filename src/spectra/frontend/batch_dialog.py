"""Batch analysis progress dialog."""

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QProgressBar,
    QPushButton, QHBoxLayout, QTextEdit,
)
from spectra.lang import t
from spectra.frontend.styles import (
    ACCENT, ACCENT_HOVER, BG_SURFACE, BG_WELL, BORDER_MID, BORDER_SUB,
    CORNER_LG, CORNER_SM, FONT_MONO, FS_BODY, FS_LG, FS_SM, SPACE_1, SPACE_3,
    SPACE_4, TEXT_PRI, TEXT_SEC, btn_qss,
)


class BatchProgressDialog(QDialog):
    cancelled = pyqtSignal()

    def keyPressEvent(self, event) -> None:      # Esc = 取消（不是直接关，要发 cancelled）
        if event.key() == Qt.Key.Key_Escape:
            self._on_cancel()
            return
        super().keyPressEvent(event)

    def __init__(self, total: int, parent=None):
        super().__init__(parent)
        self._total = total
        self._cancelled = False
        self.setWindowTitle(t("批量分析", "Batch Analysis"))
        self.setMinimumSize(480, 340)
        self.setModal(True)
        # 点遮罩不关（误触会丢进度），只认 Esc 和「取消」
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {BG_SURFACE};
                border: 1px solid {BORDER_SUB};
                border-radius: {CORNER_LG}px;
            }}
            QLabel {{
                color: {TEXT_PRI};
                background: transparent;
                border: none;
            }}
            QProgressBar {{
                background-color: {BG_WELL};
                border: 1px solid {BORDER_MID};
                border-radius: {CORNER_SM}px;
                height: 24px;
                text-align: center;
                color: {TEXT_PRI};
                font-size: {FS_BODY}px;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 {ACCENT_HOVER}, stop:1 {ACCENT});
                border-radius: {CORNER_SM - 1}px;
            }}
            QTextEdit {{
                background-color: {BG_WELL};
                border: 1px solid {BORDER_MID};
                border-radius: {CORNER_SM}px;
                color: {TEXT_SEC};
                font-family: {FONT_MONO};
                font-size: {FS_SM}px;
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 6px;
                border: none;
            }}
            QScrollBar::handle:vertical {{
                background: {BORDER_MID};
                border-radius: 3px;
            }}
        """)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(SPACE_4 + SPACE_1, SPACE_4 + SPACE_1,
                                  SPACE_4 + SPACE_1, SPACE_4 + SPACE_1)
        layout.setSpacing(SPACE_3)

        self._status_label = QLabel(t("正在分析...", "Analyzing..."))
        self._status_label.setStyleSheet(f"font-size: {FS_LG}px; font-weight: 600;")
        layout.addWidget(self._status_label)

        self._file_label = QLabel(f"0 / {self._total}")
        self._file_label.setStyleSheet(f"color: {TEXT_SEC}; font-size: {FS_BODY}px;")
        layout.addWidget(self._file_label)

        self._progress = QProgressBar()
        self._progress.setMaximum(self._total)
        self._progress.setValue(0)
        layout.addWidget(self._progress)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumHeight(150)
        layout.addWidget(self._log)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        self._cancel_btn = QPushButton(t("取消", "Cancel"))
        self._cancel_btn.setStyleSheet(btn_qss("ghost"))
        self._cancel_btn.clicked.connect(self._on_cancel)
        btn_layout.addWidget(self._cancel_btn)
        self._export_btn = QPushButton(t("导出CSV", "Export CSV"))
        self._export_btn.setEnabled(False)
        self._cancel_btn.setStyleSheet(btn_qss("ghost"))
        self._export_btn.setStyleSheet(btn_qss("primary"))
        btn_layout.addWidget(self._export_btn)
        layout.addLayout(btn_layout)

    def update_progress(self, n: int, filename: str, ok: bool = True) -> None:
        self._progress.setValue(n)
        self._file_label.setText(f"{n} / {self._total}")
        icon = "+" if ok else "!"
        self._log.append(f"[{icon}] {filename}")

    def finish(self) -> None:
        self._status_label.setText(t("分析完成 — 选择一个目标文件以导出 CSV",
                                     "Analysis complete — select a destination to export CSV"))
        self._export_btn.setEnabled(True)
        self._cancel_btn.setText(t("关闭", "Close"))

    def _on_cancel(self):
        self._cancelled = True
        self.cancelled.emit()

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled
