"""One-command standalone Windows packager & portable ZIP builder for LaplacePilot."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import __version__

FRONTEND_DIR = ROOT / "frontend"
DIST_FRONTEND = FRONTEND_DIR / "dist"
DIST_DIR = ROOT / "dist"
APP_BUNDLE_DIR = DIST_DIR / "LaplacePilot"


def build_frontend() -> None:
    npm = shutil.which("npm.cmd") or shutil.which("npm")
    if npm is None:
        default_npm = Path(r"C:\Program Files\nodejs\npm.cmd")
        if default_npm.is_file():
            npm = str(default_npm)
    if npm is None:
        if (DIST_FRONTEND / "index.html").is_file():
            print("[build] npm not found, reusing existing frontend/dist")
            return
        raise RuntimeError("npm not found and frontend/dist does not exist.")

    print("[build] Building React frontend...")
    subprocess.run([npm, "--prefix", str(FRONTEND_DIR), "run", "build"], check=True)


def build_pyinstaller() -> None:
    pyinstaller = shutil.which("pyinstaller") or str(
        Path(sys.executable).resolve().parent / "pyinstaller.exe"
    )
    if not Path(pyinstaller).is_file():
        raise RuntimeError(
            "PyInstaller is not installed. Run `.\\.venv\\Scripts\\pip.exe install pyinstaller` first."
        )

    sep = ";" if sys.platform.startswith("win") else ":"
    add_data = [
        f"{DIST_FRONTEND}{sep}frontend/dist",
        f"{ROOT / 'backend' / 'layouts'}{sep}backend/layouts",
        f"{ROOT / 'backend' / 'assets'}{sep}backend/assets",
    ]

    icon_file = ROOT / "backend" / "assets" / "app_icon.ico"
    cmd = [
        pyinstaller,
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        "LaplacePilot",
    ]
    if icon_file.is_file():
        cmd.extend(["--icon", str(icon_file)])
    cmd.extend(
        [
            "--collect-submodules",
            "uvicorn",
            "--collect-submodules",
            "webview",
            "--collect-submodules",
            "rapidocr_onnxruntime",
            "--collect-data",
            "rapidocr_onnxruntime",
            "--collect-submodules",
            "onnxruntime",
            "--collect-binaries",
            "onnxruntime",
        ]
    )
    for item in add_data:
        cmd.extend(["--add-data", item])
    cmd.append(str(ROOT / "main.py"))

    print("[build] Running PyInstaller:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    # Write .NET Framework app config so Python.Runtime.dll loads cleanly even with Windows MOTW
    netfx_cfg = APP_BUNDLE_DIR / "LaplacePilot.exe.config"
    netfx_cfg.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\r\n'
        "<configuration>\r\n"
        "  <runtime>\r\n"
        '    <loadFromRemoteSources enabled="true" />\r\n'
        "  </runtime>\r\n"
        "</configuration>\r\n",
        encoding="utf-8",
    )
    print(f"[build] Wrote .NET remote-load config: {netfx_cfg}")
    print(f"\n[build] Standalone folder ready at: {APP_BUNDLE_DIR / 'LaplacePilot.exe'}")


def build_portable_zip() -> Path:
    if not (APP_BUNDLE_DIR / "LaplacePilot.exe").is_file():
        raise RuntimeError(f"Expected built bundle at {APP_BUNDLE_DIR}")

    # Guarantee zero personal runtime data leaks into the distributed ZIP
    leaked_data = APP_BUNDLE_DIR / "data"
    if leaked_data.exists():
        shutil.rmtree(leaked_data, ignore_errors=True)
    staging = APP_BUNDLE_DIR / ".update_staging"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)

    zip_path = DIST_DIR / f"LaplacePilot-v{__version__}-win64.zip"
    if zip_path.exists():
        zip_path.unlink()

    print(f"[build] Packing portable ZIP: {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(APP_BUNDLE_DIR.rglob("*")):
            if not file_path.is_file():
                continue
            arcname = Path("LaplacePilot") / file_path.relative_to(APP_BUNDLE_DIR)
            zf.write(file_path, arcname=arcname.as_posix())

    sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[build] Portable ZIP ready: {zip_path} ({size_mb:.1f} MB)")
    print(f"[build] SHA-256: {sha256}")
    return zip_path


def main() -> None:
    build_frontend()
    build_pyinstaller()
    build_portable_zip()


if __name__ == "__main__":
    main()
