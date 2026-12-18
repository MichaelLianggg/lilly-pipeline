#!/usr/bin/env bash
# One-click start for the G1 console: run it in a terminal, or double-click it in the file manager
# (choose "Run"). It installs nothing on the PC; if something the window needs is missing, it says which
# command to run.
#
#   console/start.sh
#
# The console runs on the system Python (/usr/bin/python3), not on whatever python comes first in PATH:
# a conda Python loads its own X11 libraries, and Qt then crashes (segmentation fault). uv keeps the
# console's Python packages (Qt, paramiko) in its cache, ~/.cache/uv.
#
# Started without a terminal (double-click), it first reads your shell's startup file (~/.bashrc), so the
# robot processes the console starts get the same PATH, CUDA and TensorRT settings as from a terminal.
# Its output then goes to ~/.g1_console/launcher.log, and errors are shown in a dialog.

set -u

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
HERE="$(dirname "$SELF")"
ROOT="$(dirname "$HERE")"
APP="$HERE/g1_console.py"
STATE="$HOME/.g1_console"
LOG="$STATE/launcher.log"
LOCK="$STATE/console.lock"
ALREADY_OPEN=75 # exit code of flock when another console holds the lock
NL=$'\n'

case "${1:-}" in
    "") ;;
    -h | --help) sed -n '2,14s/^# \{0,1\}//p' "$SELF"; exit 0 ;;
    *) echo "usage: console/start.sh" >&2; exit 2 ;;
esac

mkdir -p "$STATE"
if [ -t 1 ]; then TTY=1; else TTY=0; fi

if [ "$TTY" = 0 ]; then
    [ "$(stat -c %s "$LOG" 2>/dev/null || echo 0)" -gt 1000000 ] && : >"$LOG"
    exec >>"$LOG" 2>&1 </dev/null
    if [ -z "${G1_CONSOLE_ENV:-}" ]; then
        echo "=== $(date '+%F %T') start.sh"
        # Same environment as a terminal: run again inside an interactive shell, which reads ~/.bashrc
        # (or ~/.zshrc). Its stderr (only "no job control" warnings without a terminal) is dropped; the
        # second run sends its own output to the log again.
        case "${SHELL:-bash}" in */zsh | zsh) shell=zsh ;; *) shell=bash ;; esac
        export G1_CONSOLE_ENV=1
        exec "$shell" -ic 'exec "$0"' "$SELF" 2>/dev/null
    fi
fi
unset G1_CONSOLE_ENV
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH" # where the uv installer puts uv

if [ "$TTY" = 1 ]; then OUTPUT="the output above"; else OUTPUT="$LOG"; fi

say() { # a progress message: printed, and shown as a notification when there is no terminal
    echo "$*"
    if [ "$TTY" = 0 ] && command -v notify-send >/dev/null; then
        notify-send -a "G1 Console" "G1 Console" "$*" || true
    fi
}

fail() { # print the error, show it in a dialog when there is no terminal, and stop
    printf 'Error: %s\n' "$*" >&2
    if [ "$TTY" = 0 ]; then
        if command -v zenity >/dev/null; then
            zenity --error --no-markup --title="G1 Console" --width=560 --text="$*" 2>/dev/null
        elif command -v notify-send >/dev/null; then
            notify-send -u critical -a "G1 Console" "G1 Console" "$*"
        fi
    fi
    exit 1
}

check_uv() {
    command -v uv >/dev/null && return
    fail "uv is not installed. Install it once in a terminal, then start again:${NL}  curl -LsSf https://astral.sh/uv/install.sh | sh${NL}(see https://docs.astral.sh/uv/getting-started/installation/)"
}

check_xcb_cursor() { # Qt 6.5+ cannot open a window on X11 without libxcb-cursor.so.0
    case "${QT_QPA_PLATFORM:-}" in "" | xcb*) ;; *) return ;; esac
    if [ -z "${QT_QPA_PLATFORM:-}" ] && [ "${XDG_SESSION_TYPE:-}" = wayland ]; then return; fi
    local ldconfig
    ldconfig="$(command -v ldconfig || echo /sbin/ldconfig)"
    "$ldconfig" -p 2>/dev/null | grep -q 'libxcb-cursor\.so\.0' && return
    fail "Qt needs the system library libxcb-cursor0 to open a window. Install it once in a terminal, then start again:${NL}  sudo apt install libxcb-cursor0"
}

# The system Python if it is recent enough, else a Python that uv downloads into its own folder.
if /usr/bin/python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then
    PYTHON=(--python /usr/bin/python3)
else
    PYTHON=(--managed-python)
fi

prepare_env() { # download Qt and paramiko once; later starts reuse uv's cached environment
    uv sync "${PYTHON[@]}" --script "$APP" --check -q >/dev/null 2>&1 && return
    say "Downloading the console's Python packages (Qt, paramiko). The first time takes a minute or two…"
    uv sync "${PYTHON[@]}" --script "$APP" || fail "Downloading the console's Python packages failed; see $OUTPUT."
}

already_open() {
    if command -v wmctrl >/dev/null && wmctrl -a "G1 Console" 2>/dev/null; then
        return # brought the open window to the front
    fi
    say "G1 Console is already open. If you cannot see its window, close it with: pkill -f console/g1_console.py"
}

if ! flock -n "$LOCK" true; then
    already_open
    exit 0
fi
check_uv
check_xcb_cursor
prepare_env

cd "$ROOT" || fail "Cannot enter $ROOT"
if [ "$TTY" = 1 ]; then
    exec flock -n -o -E "$ALREADY_OPEN" "$LOCK" uv run -q "${PYTHON[@]}" --script "$APP"
fi
flock -n -o -E "$ALREADY_OPEN" "$LOCK" uv run -q "${PYTHON[@]}" --script "$APP"
rc=$?
case "$rc" in
    0) ;;
    "$ALREADY_OPEN") already_open ;;
    129 | 130 | 137 | 143) exit "$rc" ;; # stopped on purpose (logout, Ctrl-C, kill); nothing to show
    *) fail "The console stopped with an error (exit code $rc). Last lines of $LOG:${NL}${NL}$(tail -n 15 "$LOG")" ;;
esac
