"""Punto di ingresso: ``python -m trovavolti`` e l'eseguibile della .app."""

import sys


def run() -> int:
    if "--self-test" in sys.argv:
        from .selftest import main as selftest
        return selftest(sys.argv[sys.argv.index("--self-test") + 1:])
    from .ui.app import main
    return main()


if __name__ == "__main__":
    sys.exit(run())
