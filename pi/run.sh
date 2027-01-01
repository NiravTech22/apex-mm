#!/usr/bin/env bash
# Runs one APEX job. systemd calls this; settings come from ~/.config/apex/apex.env.
set -euo pipefail
cd "$(dirname "$0")/.."
apex=.venv/bin/apex-mm
private="${APEX_PRIVATE:-$HOME/.config/apex}"

free_mb=$(df -Pm . | awk 'NR==2 {print $4}')
if [ "$free_mb" -lt 1000 ]; then
  echo "Less than 1 GB of disk left; not starting. Move old recordings off the Pi." >&2
  exit 1
fi

# Alerts are switched on by setting APEX_NTFY_URL, without editing files that git tracks.
for name in kalshi alerts; do
  if [ -n "${APEX_NTFY_URL:-}" ]; then
    sed 's/ntfy: {enabled: false}/ntfy: {enabled: true}/' "configs/$name.yaml" > "$private/$name.yaml"
  else
    cp "configs/$name.yaml" "$private/$name.yaml"
  fi
done

case "${1:-}" in
  record)
    args=()
    for series in ${APEX_SERIES:-}; do args+=(--series "$series"); done
    if [ ${#args[@]} -eq 0 ]; then echo "APEX_SERIES is empty: nothing to record" >&2; exit 0; fi
    exec "$apex" kalshi record "${args[@]}" --interval "${APEX_RECORD_SECONDS:-300}" --count 1000000
    ;;
  scan)
    exec "$apex" kalshi scan --interval "${APEX_SCAN_SECONDS:-1800}" --config "$private/kalshi.yaml"
    ;;
  stocks)
    if [ -z "${APCA_API_KEY_ID:-}" ]; then echo "No Alpaca keys: stock outlook skipped" >&2; exit 0; fi
    "$apex" stocks update --watchlist "${APEX_WATCHLIST:-configs/watchlist.txt}"
    exec "$apex" stocks outlook --send --channels-config "$private/alerts.yaml" \
      --watchlist "${APEX_WATCHLIST:-configs/watchlist.txt}"
    ;;
  *) echo "usage: pi/run.sh record|scan|stocks" >&2; exit 2 ;;
esac
