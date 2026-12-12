#!/usr/bin/env sh
# Start ChatLens on Linux/macOS. Creates .venv and installs dependencies on first run,
# and reinstalls when pyproject.toml changes. Any arguments are passed to chatlens
# (e.g. ./start.sh --debug, ./start.sh --reset).
set -eu

cd "$(dirname "$0")"
VENV=.venv
MARKER="$VENV/.chatlens-installed"

find_python() {
    for cmd in python3 python; do
        if command -v "$cmd" >/dev/null 2>&1 &&
           "$cmd" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
            echo "$cmd"
            return 0
        fi
    done
    return 1
}

if [ ! -x "$VENV/bin/python" ]; then
    PY=$(find_python) || { echo "ChatLens needs Python 3.10 or newer (python3 not found)." >&2; exit 1; }
    echo "Creating virtual environment in $VENV ..."
    "$PY" -m venv "$VENV" || {
        echo "Could not create the venv. On Debian/Ubuntu: sudo apt install python3-venv" >&2
        exit 1
    }
fi

if [ ! -f "$MARKER" ] || [ pyproject.toml -nt "$MARKER" ]; then
    echo "Installing ChatLens and its dependencies (first run takes a minute) ..."
    # venvs made by some tools (e.g. uv) have no pip; add it if missing
    "$VENV/bin/python" -m pip --version >/dev/null 2>&1 || "$VENV/bin/python" -m ensurepip --upgrade >/dev/null
    # Keep the console clean: build chatter goes to a log that's shown only if the install fails.
    LOG="$VENV/install.log"
    if ! "$VENV/bin/python" -m pip install --disable-pip-version-check -q -e . >"$LOG" 2>&1; then
        cat "$LOG" >&2
        echo "Install failed (full log: $LOG)" >&2
        exit 1
    fi
    touch "$MARKER"
fi

exec "$VENV/bin/python" -m chatlens "$@"
