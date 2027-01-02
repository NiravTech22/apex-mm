#!/usr/bin/env bash
# Sets up APEX on a 64-bit Raspberry Pi OS. Safe to run again, for example after git pull.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
private="$HOME/.config/apex"

if [ "$(id -u)" -eq 0 ]; then echo "Run this as your normal user, without sudo." >&2; exit 1; fi
if [ "$(getconf LONG_BIT)" != 64 ]; then
  echo "This needs 64-bit Raspberry Pi OS. Reflash the card with the 64-bit Lite version." >&2
  exit 1
fi

echo "1/4 System packages"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv

echo "2/4 Python 3.12 and APEX (a few minutes)"
[ -x "$HOME/.local/apex-tools/bin/uv" ] || python3 -m venv "$HOME/.local/apex-tools"
"$HOME/.local/apex-tools/bin/python" -m pip install -q --upgrade uv
uv="$HOME/.local/apex-tools/bin/uv"
[ -x .venv/bin/python ] || "$uv" venv -q --python 3.12 .venv
"$uv" pip install -q --python .venv/bin/python --no-deps -e .
"$uv" pip install -q --python .venv/bin/python -r requirements-lite.txt

echo "3/4 Settings"
mkdir -p "$private"
chmod 700 "$private"
if [ ! -f "$private/apex.env" ]; then
  (umask 077 && cp pi/apex.env.example "$private/apex.env")
fi

echo "4/4 Background jobs"
for unit in pi/systemd/*; do
  sed -e "s|@ROOT@|$root|g" -e "s|@USER@|$(id -un)|g" -e "s|@HOME@|$HOME|g" "$unit" |
    sudo tee "/etc/systemd/system/$(basename "$unit")" > /dev/null
done
sudo systemctl daemon-reload

echo
echo "Testing offline:"
.venv/bin/apex-mm kalshi demo > /dev/null && echo "  demo ok"
echo "Testing live Kalshi data:"
if .venv/bin/apex-mm kalshi probe; then
  sudo systemctl enable --now apex-scan.service apex-record.service apex-stocks.timer
  sudo systemctl restart apex-scan.service apex-record.service
  echo
  echo "Running. Edit $private/apex.env, then run pi/install.sh again to apply it."
else
  echo "The live check failed, so no background job was started. Send the message above." >&2
  exit 1
fi
