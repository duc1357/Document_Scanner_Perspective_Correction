# -*- mode: python ; coding: utf-8 -*-
"""
File cấu hình PyInstaller (`DocuScan.spec`) — Tuần 7 (TV5: Khánh)
Đóng gói ứng dụng Desktop `desktop_app.py` kèm:
  - Package thuật toán lõi `modules/`
  - Mô hình ngôn ngữ OCR `assets/tessdata/` (Tiếng Việt & Tiếng Anh)
  - Bộ ảnh mẫu chuẩn 0° `assets/templates/` (cho Module 3 ORB + RANSAC)
  - Thư viện giao diện `customtkinter` & `pymupdf`
"""

import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

datas = [
    ("assets/tessdata", "assets/tessdata"),
    ("assets/templates", "assets/templates"),
    ("modules", "modules"),
]
datas += collect_data_files("customtkinter")

hiddenimports = [
    "cv2",
    "numpy",
    "PIL",
    "pymupdf",
    "customtkinter",
    "modules.edge_detector",
    "modules.perspective_warp",
    "modules.orientation_corrector",
    "modules.image_enhancer",
]
hiddenimports += collect_submodules("pymupdf")

a = Analysis(
    ["desktop_app.py"],
    pathex=[os.path.abspath(".")],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "scipy", "pandas", "notebook", "jupyter"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DocuScan",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # Ẩn cửa sổ terminal đen khi chạy file .exe trên máy thi vấn đáp
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="DocuScan",
)
