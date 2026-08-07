# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec file for DRT desktop GUI (PyQt6)."""

import os

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_submodules,
    copy_metadata,
)

block_cipher = None

PROJECT_ROOT = os.path.dirname(os.path.abspath(SPEC))

# Collect all DRT submodules
drt_hiddenimports = collect_submodules("drt")

# Additional hidden imports
extra_hiddenimports = [
    "PyQt6",
    "PyQt6.QtCore",
    "PyQt6.QtGui",
    "PyQt6.QtWidgets",
    "pydantic",
    "pydantic.deprecated.decorator",
    "scipy.stats",
    "scipy.ndimage",
    "scipy.special",
    "scipy.special._cdflib",
    "xarray",
    "netCDF4",
    "cftime",
    "openpyxl",
    "matplotlib",
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_agg",
    "numpy",
    "pandas",
    "requests",
    "importlib.resources",
    "importlib.metadata",
    "pkg_resources",
]

all_hiddenimports = drt_hiddenimports + extra_hiddenimports

# Collect data files
datas = []

# DRT package data (Excel files, logos)
drt_data = collect_data_files("drt.data")
datas += drt_data

a = Analysis(
    [os.path.join(PROJECT_ROOT, "launcher.py")],
    pathex=[os.path.join(PROJECT_ROOT, "src")],
    binaries=[],
    datas=datas,
    hiddenimports=all_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "test",
        "pytest",
        "streamlit",
    ],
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
    name="DRT",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=os.path.join(PROJECT_ROOT, "src", "drt", "data", "cirp-logo.png"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="DRT",
)
