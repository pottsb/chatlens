#!/usr/bin/env sh
# Install a desktop menu entry for this ChatLens checkout (Linux).
# It launches the repo's start.sh, so it keeps working from the .venv without anything on PATH.
# Usage: packaging/install-desktop-entry.sh [--uninstall]
set -eu

REPO=$(cd "$(dirname "$0")/.." && pwd -P)
DATA_HOME=${XDG_DATA_HOME:-"$HOME/.local/share"}
APPS="$DATA_HOME/applications"
TARGET="$APPS/chatlens.desktop"

refresh_db() {
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "$APPS" >/dev/null 2>&1 || true
    fi
}

if [ "${1:-}" = "--uninstall" ]; then
    rm -f "$TARGET"
    refresh_db
    echo "Removed $TARGET"
    exit 0
fi

if [ ! -f "$REPO/start.sh" ]; then
    echo "start.sh not found in $REPO" >&2
    exit 1
fi

# Quote the path per the Desktop Entry spec: wrap in double quotes, backslash-escape
# " ` $ and \ inside, then escape \ again for the string value, and double % (field codes).
exec_arg=$(printf '%s' "$REPO/start.sh" | sed -e 's/[\\"`$]/\\&/g' -e 's/\\/\\\\/g' -e 's/%/%%/g')
# TryExec is a plain string value: only \ needs escaping.
try_exec=$(printf '%s' "$REPO/start.sh" | sed -e 's/\\/\\\\/g')
# Newlines can't be represented in a desktop entry at all.
case "$REPO" in
    *"
"*) echo "The repository path contains a newline; cannot create a desktop entry." >&2; exit 1 ;;
esac

mkdir -p "$APPS"
cat >"$TARGET" <<DESKTOP
[Desktop Entry]
Type=Application
Name=ChatLens
Comment=Translate game chat from a screen region
Exec="$exec_arg"
TryExec=$try_exec
Icon=accessories-dictionary
Terminal=false
Categories=Utility;Game;
StartupWMClass=chatlens
DESKTOP
chmod 644 "$TARGET"
refresh_db
echo "Installed $TARGET"
echo "  Exec=\"$exec_arg\""
echo "Run ./start.sh once from a terminal first so the dependencies get installed."
