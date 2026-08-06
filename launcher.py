"""Launcher for the DRT desktop GUI — entry point for PyInstaller bundling."""

import sys


def main() -> None:
    from drt.gui.app import main as gui_main
    gui_main()


if __name__ == "__main__":
    main()
