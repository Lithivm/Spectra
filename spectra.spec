# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_data_files

a = Analysis(
    ['main.py'],
    pathex=['src'],
    binaries=[],
    datas=[
        *collect_data_files('mutagen'),
        ('src/spectra/assets/logo.png', 'assets'),
        ('src/spectra/assets/logo_mark.png', 'assets'),
        ('src/spectra/frontend/shaders/spectrogram.vert', 'spectra/frontend/shaders'),
        ('src/spectra/frontend/shaders/spectrogram.frag', 'spectra/frontend/shaders'),
    ],
    hiddenimports=[
        'pyloudnorm',
        'pyloudnorm.iirfilter',
        'pyfftw',
        'pyfftw.interfaces',
        'scipy.signal',
        'scipy.special.cython_special',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # ── 项目自己不用的 UI / 科学计算大件 ──
        'matplotlib',
        'tkinter',
        '_tkinter',
        'tcl',
        'tk',
        'tensorflow',
        'torch',
        'sympy',
        'pytest',
        'doctest',
        'ensurepip',
        'venv',
        'lib2to3',
        'xmlrpc',
        'babel',
        'sphinx',
        'setuptools',
        'pkg_resources',
        # 注意：'scipy.optimize._highspy' 不能排 —— scipy.optimize 的 __init__
        # 顶层就会 import _linprog_highs → _highspy，排掉启动即 ModuleNotFoundError
        # （2026-12 实测，它值 6.4 MB 但买不了）。
        # ── 从不 import、但打包机上装着，静态分析会顺着条件导入整包收进来 ──
        # 实测（2026-12）：polars 一家占 50 MB（压缩后），botocore 14 MB，
        # 整条链是 pandas/narwhals ⇄ polars + boto3/lxml/cryptography。
        # 这些名字留着是为了防复发：即使某个依赖又把它们拉进来也不进包。
        'polars',
        'pyarrow',
        'narwhals',
        'pandas',
        'sklearn',
        'PIL',
        'boto3',
        'botocore',
        's3transfer',
        'lxml',
        'bs4',
        'cryptography',
        'requests',
        'urllib3',
        'fsspec',
        # ── DSP 已本地化（backend/dsp.py），这些不再需要 ──
        'librosa',
        'numba',
        'llvmlite',
        'soxr',
        'audioread',
        'pooch',
        'joblib',
        'msgpack',
        'lazy_loader',
    ],
    noarchive=False,
    # 只能是 0。optimize=2（-OO）会剥掉 docstring，而 numpy 的
    # numpy/_core/overrides.py 用 add_docstring(func, func.__doc__) 注册 API，
    # __doc__ 变 None 时启动即崩：TypeError: argument docstring of
    # add_docstring should be a str（2026-12 实测）。
    optimize=0,
)
pyz = PYZ(a.pure)

# 软件 OpenGL 回退（19.7 MB 原始 / 7.3 MB 压缩）。只在显卡驱动缺失 /
# 远程桌面时才被 Qt 用到；没有它 Qt 回退到系统 opengl32.dll。要去掉这一行
# 就得接受那类机器黑屏 —— 目前的取舍是：包小优先，文档里写清。
a.binaries = [b for b in a.binaries if not b[0].lower().endswith('opengl32sw.dll')]

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Spectra',
    icon=r'src\spectra\assets\logo.ico',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # UPX 从来没用上（PATH 里没有），旧 spec 里的 upx_exclude 还写着
    # *.cp310-*.pyd —— 现在是 3.13。与其留个假的开关，不如关掉。
    upx=False,
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name='Spectra',
)
