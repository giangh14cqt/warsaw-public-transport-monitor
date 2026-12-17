#!/usr/bin/env bash
# ==============================================================================
# Warsaw Transit Historian - 6-Hourly Google Drive Backup Script
# Synchronizes raw Bronze responses, Silver trajectory fixes, and Gold stop events
# to Google Drive via rclone (every 6h at :30).
# ==============================================================================

set -euo pipefail

# Ensure standard PATH and rootless Docker socket are available under cron
export PATH="$HOME/bin:$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin:${PATH:-}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if [ -z "${DOCKER_HOST:-}" ] && [ -S "$XDG_RUNTIME_DIR/docker.sock" ]; then
    export DOCKER_HOST="unix://$XDG_RUNTIME_DIR/docker.sock"
fi

# Determine script directory (project root)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Automatically load .env if present
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.env"
    set +a
fi

# Configuration (overridable via environment variables or .env)
RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive}"
HISTORIAN_DEST_FOLDER="${HISTORIAN_DEST_FOLDER:-${HISTORIAN_BACKUP_DEST:-WarsawDelayTelemetry/data/historian}}"
HISTORIAN_SOURCE_DIR="${HISTORIAN_SOURCE_DIR:-$SCRIPT_DIR/data/historian}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
LOG_FILE="$LOG_DIR/backup_historian.log"

mkdir -p "$LOG_DIR"

# Pause check (touch .pause_backup or set PAUSE_HISTORIAN_BACKUP=1 to hold backup)
if [ -f "$SCRIPT_DIR/.pause_backup" ] || [ -f "$SCRIPT_DIR/.pause_historian_backup" ] || [ "${PAUSE_HISTORIAN_BACKUP:-0}" = "1" ]; then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%SZ')] Backup is paused via .pause_backup flag. Exiting cleanly." >> "$LOG_FILE"
    exit 0
fi

# Determine full rclone target
if [[ "$HISTORIAN_DEST_FOLDER" == *":"* ]]; then
    FULL_TARGET="$HISTORIAN_DEST_FOLDER"
else
    FULL_TARGET="$RCLONE_REMOTE:$HISTORIAN_DEST_FOLDER"
fi

echo "==================================================================" >> "$LOG_FILE"
echo "[$(date -u '+%Y-%m-%d %H:%M:%SZ')] Starting Historian Google Drive backup..." >> "$LOG_FILE"
echo "Source: $HISTORIAN_SOURCE_DIR" >> "$LOG_FILE"
echo "Destination: $FULL_TARGET" >> "$LOG_FILE"

if [ ! -d "$HISTORIAN_SOURCE_DIR" ]; then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%SZ')] WARNING: Source directory '$HISTORIAN_SOURCE_DIR' does not exist yet. Nothing to backup." >> "$LOG_FILE"
    exit 0
fi

# 1. Run Bronze hourly compaction for completed past hours
PYTHON_EXEC="python3"
if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_EXEC="$SCRIPT_DIR/.venv/bin/python"
fi

echo "[$(date -u '+%Y-%m-%d %H:%M:%SZ')] Running hourly bronze compaction for finished hours..." >> "$LOG_FILE"
"$PYTHON_EXEC" -m src.historian.compact >> "$LOG_FILE" 2>&1 || {
    echo "[$(date -u '+%Y-%m-%d %H:%M:%SZ')] WARNING: Bronze compaction encountered errors, continuing backup." >> "$LOG_FILE"
}

# 2. Run rclone copy (uploads new or modified files; never deletes)
# Excludes active temporary files, loose tick files (only bundles are uploaded), and extracted GTFS
rclone copy "$HISTORIAN_SOURCE_DIR" "$FULL_TARGET" \
    --fast-list \
    --transfers=8 \
    --checkers=16 \
    --exclude "*.tmp" \
    --exclude "gtfs/*/**" \
    --exclude "**/tick_*.gz" \
    --log-file="$LOG_FILE" \
    --log-level=INFO

echo "[$(date -u '+%Y-%m-%d %H:%M:%SZ')] Historian backup completed successfully." >> "$LOG_FILE"
echo "==================================================================" >> "$LOG_FILE"
