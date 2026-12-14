# -*- mode: python ; coding: utf-8 -*-
# Configurazione PyInstaller per "Trova Volti.app" (macOS, Apple Silicon).
# Si usa tramite build.sh:  .venv/bin/pyinstaller --noconfirm --clean TrovaVolti.spec

import sys
from pathlib import Path

ROOT = Path(SPECPATH)
sys.path.insert(0, str(ROOT / "src"))
from trovavolti.config import APP_NAME, APP_VERSION, BUNDLE_ID  # noqa: E402

datas = [
    (str(ROOT / "models" / "det_500m.onnx"), "models"),
    (str(ROOT / "models" / "w600k_mbf.onnx"), "models"),
    (str(ROOT / "models" / "SHA256SUMS"), "models"),
    (str(ROOT / "assets" / "AppIcon.png"), "assets"),
]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "src")],
    datas=datas,
    hiddenimports=["trovavolti.selftest"],
    excludes=[
        "tkinter", "pytest", "IPython", "matplotlib",
        # moduli Qt non usati
        "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets",
        "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDesigner", "PySide6.QtUiTools",
        "PySide6.QtXml", "PySide6.QtConcurrent", "PySide6.QtDBus", "PySide6.QtHelp",
        "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets", "PySide6.QtPrintSupport",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TrovaVolti",
    console=False,
    argv_emulation=False,
    target_arch="arm64",
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "assets" / "AppIcon.icns"),
)

coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="TrovaVolti")

app = BUNDLE(
    coll,
    name=f"{APP_NAME}.app",
    icon=str(ROOT / "assets" / "AppIcon.icns"),
    bundle_identifier=BUNDLE_ID,
    version=APP_VERSION,
    info_plist={
        "CFBundleName": APP_NAME,
        "CFBundleDisplayName": APP_NAME,
        "CFBundleShortVersionString": APP_VERSION,
        "CFBundleVersion": APP_VERSION,
        "CFBundleDevelopmentRegion": "it",
        "LSApplicationCategoryType": "public.app-category.photography",
        "LSMinimumSystemVersion": "14.4",
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,  # segue modalità chiara/scura
        "NSHumanReadableCopyright": "Uso personale. Modelli InsightFace: solo uso non commerciale.",
        # Testi mostrati da macOS quando l'app legge foto in queste cartelle
        "NSDesktopFolderUsageDescription": "Trova Volti legge le foto della cartella che scegli per cercare una persona. Le foto non vengono modificate né inviate altrove.",
        "NSDocumentsFolderUsageDescription": "Trova Volti legge le foto della cartella che scegli per cercare una persona. Le foto non vengono modificate né inviate altrove.",
        "NSDownloadsFolderUsageDescription": "Trova Volti legge le foto della cartella che scegli per cercare una persona. Le foto non vengono modificate né inviate altrove.",
        "NSRemovableVolumesUsageDescription": "Trova Volti legge le foto della cartella che scegli, anche su dischi esterni. Le foto non vengono modificate né inviate altrove.",
        "NSNetworkVolumesUsageDescription": "Trova Volti legge le foto della cartella che scegli, anche su dischi di rete. Le foto non vengono modificate né inviate altrove.",
    },
)
