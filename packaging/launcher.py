"""Script di avvio usato da PyInstaller per l'eseguibile della .app."""

import sys

from trovavolti.__main__ import run

if __name__ == "__main__":
    sys.exit(run())
