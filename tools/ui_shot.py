"""Render the main window to PNG — for reviewing UI changes without a real screen.

用法（仓库根目录）：
    python tools/ui_shot.py out.png [音频文件]

为什么不是直接 `w.grab()`：
- 用 offscreen 平台（不弹窗、CI 也能跑），但 offscreen 看不到系统字体，
  所以显式把 Segoe UI / 微软雅黑 / Consolas 装进去，否则中文全是豆腐块；
- `MetadataPanel.clear()` 用 deleteLater 回收旧行，不手动冲一次延迟删除，
  旧的「空态」标签会继续盖在新内容上面（截图假象）。
- QOpenGLWidget 在 offscreen 下没有 GL 上下文，声谱图区域会是空的 —— 这里
  看的是 chrome / 排版 / 配色，不是渲染结果。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                      # noqa: E402
import soundfile as sf                  # noqa: E402
from PyQt6.QtCore import QCoreApplication, QEvent   # noqa: E402
from PyQt6.QtGui import QFontDatabase               # noqa: E402
from PyQt6.QtTest import QTest                      # noqa: E402
from PyQt6.QtWidgets import QApplication            # noqa: E402

from spectra.frontend.main_window import MainWindow  # noqa: E402
from spectra.frontend.workers import _LoadWorker     # noqa: E402

FONTS = ("msyh.ttc", "msyhbd.ttc", "consola.ttf", "segoeui.ttf", "segoeuib.ttf")


def _flush(app: QApplication, rounds: int = 4) -> None:
    for _ in range(rounds):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def _demo_audio() -> Path:
    path = Path(os.environ.get("TEMP", "/tmp")) / "spectra_ui_shot.wav"
    sr, dur = 44100, 3.0
    t = np.arange(int(sr * dur)) / sr
    body = (0.30 * np.sin(2 * np.pi * 440 * t)
            + 0.15 * np.sin(2 * np.pi * 1760 * t)
            + 0.05 * np.sin(2 * np.pi * 5200 * t))
    env = np.exp(-((t - 1.5) ** 2) / 0.6)
    left = (body * env).astype(np.float32)
    sf.write(path, np.stack([left, left * 0.6], axis=1), sr, subtype="PCM_16")
    return path


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]).resolve()
    audio = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else _demo_audio()

    app = QApplication([])
    fonts_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name in FONTS:
        candidate = fonts_dir / name
        if candidate.exists():
            QFontDatabase.addApplicationFont(str(candidate))

    window = MainWindow()
    window.resize(1440, 880)
    window.show()
    _flush(app)

    loader = _LoadWorker(audio)
    loader.run()
    window._load_worker = loader
    window._on_load_done()
    _flush(app)

    analyzer = window._analyzer
    freqs, times, db = analyzer.spectrogram_db(n_fft=2048, mode="standard")
    window._on_spectrum_done(freqs, times, db, "standard")
    window._empty_hint.hide()          # 真实流程里由 stream_init / load_done 隐藏
    window._meta.load_metadata(analyzer)
    window._meta.load_analysis(analyzer.analyze_quality())
    _flush(app, rounds=6)
    # 元数据面板是错峰淡入（140ms/行）—— 不等动画跑完，grab 出来是透明的
    QTest.qWait(450)
    _flush(app, rounds=2)

    out.parent.mkdir(parents=True, exist_ok=True)
    window.grab().save(str(out))
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
