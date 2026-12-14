#!/usr/bin/env bash
# Crea "Trova Volti.app": ambiente virtuale, dipendenze, modelli, icona, test, build.
#
#   ./build.sh               build completa (con test)
#   SKIP_TESTS=1 ./build.sh  salta i test
#   PYTHON=/percorso/python3.12 ./build.sh   usa un Python 3.12 specifico
#
# Serve la rete solo qui (per scaricare le dipendenze); l'app poi funziona offline.
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(pwd)"
APP_NAME="Trova Volti"
VENV="$ROOT/.venv"
APP="$ROOT/dist/$APP_NAME.app"

say()  { printf "\n\033[1m==> %s\033[0m\n" "$*"; }
fail() { printf "\n\033[31mErrore: %s\033[0m\n" "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || fail "questa build è solo per macOS."
[[ "$(uname -m)" == "arm64" ]]  || fail "serve un Mac Apple Silicon (arm64)."

# --- Python 3.12 ---------------------------------------------------------------------------
find_python() {
  local c
  for c in "${PYTHON:-}" /opt/homebrew/bin/python3.12 "$(command -v python3.12 || true)" \
           "$HOME/.pyenv/versions/"3.12*/bin/python3.12 /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12; do
    [[ -n "$c" && -x "$c" ]] || continue
    if "$c" -c 'import sys, platform; sys.exit(0 if sys.version_info[:2] == (3, 12) and platform.machine() == "arm64" else 1)' 2>/dev/null; then
      echo "$c"; return 0
    fi
  done
  return 1
}

say "Cerco Python 3.12"
PY="$(find_python)" || fail "Python 3.12 (arm64) non trovato. Installalo con:  brew install python@3.12"
echo "Uso $PY ($("$PY" --version))"

# --- ambiente virtuale e dipendenze --------------------------------------------------------
if [[ -x "$VENV/bin/python" ]] && ! "$VENV/bin/python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)'; then
  say "L'ambiente virtuale esistente non è Python 3.12: lo ricreo"
  rm -rf "$VENV"
fi
if [[ ! -x "$VENV/bin/python" ]]; then
  say "Creo l'ambiente virtuale in .venv"
  "$PY" -m venv "$VENV"
fi
say "Installo le dipendenze (versioni fissate in requirements*.txt)"
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check --upgrade "pip==26.3.1"
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check -r requirements-dev.txt

# --- modelli ONNX (inclusi nella .app) -----------------------------------------------------
say "Controllo i modelli InsightFace buffalo_s"
mkdir -p models
for f in det_500m.onnx w600k_mbf.onnx; do
  if [[ ! -f "models/$f" && -f "$HOME/.insightface/models/buffalo_s/$f" ]]; then
    echo "Copio $f da ~/.insightface/models/buffalo_s"
    cp "$HOME/.insightface/models/buffalo_s/$f" "models/$f"
  fi
done
if [[ ! -f models/det_500m.onnx || ! -f models/w600k_mbf.onnx ]]; then
  echo "Scarico buffalo_s.zip dalla release ufficiale di InsightFace"
  TMP="$(mktemp -d)"
  curl -fL --retry 3 -o "$TMP/buffalo_s.zip" \
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
  unzip -o -j -q "$TMP/buffalo_s.zip" "*det_500m.onnx" "*w600k_mbf.onnx" -d models
  rm -rf "$TMP"
fi
(cd models && shasum -a 256 -c SHA256SUMS) || fail "i modelli non corrispondono ai checksum attesi."

# --- icona ----------------------------------------------------------------------------------
if [[ ! -f assets/AppIcon.icns || ! -f assets/AppIcon.png ]]; then
  say "Genero l'icona"
  "$VENV/bin/python" tools/make_icon.py
fi

# --- test ----------------------------------------------------------------------------------
if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
  say "Eseguo i test"
  QT_QPA_PLATFORM=offscreen "$VENV/bin/python" -m pytest -q
fi

# --- build ---------------------------------------------------------------------------------
say "Costruisco la .app con PyInstaller"
rm -rf build "dist/$APP_NAME.app" dist/TrovaVolti
"$VENV/bin/pyinstaller" --noconfirm --clean --log-level WARN TrovaVolti.spec
[[ -d "$APP" ]] || fail "la .app non è stata creata."

say "Verifico la .app (modelli e riconoscimento, senza interfaccia)"
"$APP/Contents/MacOS/TrovaVolti" --self-test "$ROOT/tests/fixtures/photos" \
  "$ROOT/tests/fixtures/photos/ref_biden_2021.jpg" | tail -n 6

SIZE="$(du -sh "$APP" | cut -f1)"
say "Fatto"
cat <<EOF

  La app è qui:   $APP   ($SIZE)

  Per aprirla:    open "$APP"
  Per installarla nella cartella Applicazioni:
                  ditto "$APP" "/Applications/$APP_NAME.app"

EOF
