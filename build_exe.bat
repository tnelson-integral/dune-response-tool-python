@echo off
REM Build script for DRT Desktop GUI executable
REM Produces dist\DRT\DRT.exe

echo ============================================
echo  Dune Response Tool - Build Executable
echo ============================================
echo.

REM Check Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found in PATH.
    exit /b 1
)

REM Install PyInstaller if not present
pip show pyinstaller >nul 2>&1
if errorlevel 1 (
    echo Installing PyInstaller...
    pip install pyinstaller>=6.0
    if errorlevel 1 (
        echo ERROR: Failed to install PyInstaller.
        exit /b 1
    )
)

REM Install the DRT package with GUI extras
echo Installing DRT package with GUI dependencies...
pip install -e .[gui] >nul 2>&1

REM Run PyInstaller
echo.
echo Building executable...
echo.
python -m PyInstaller drt.spec --clean --noconfirm

if errorlevel 1 (
    echo.
    echo ERROR: Build failed. Check output above for details.
    exit /b 1
)

echo.
echo ============================================
echo  Build complete!
echo  Output: dist\DRT\DRT.exe
echo ============================================
echo.
echo To run: double-click dist\DRT\DRT.exe
