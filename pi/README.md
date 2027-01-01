# APEX on a Raspberry Pi

Needs 64-bit Raspberry Pi OS. From the project folder: `./pi/install.sh`

Settings live in `~/.config/apex/apex.env`. Run the installer again after changing them or
after `git pull`.

| Job | Runs | Look at it |
|---|---|---|
| `apex-scan` | every 30 minutes | `journalctl -u apex-scan -n 50` |
| `apex-record` | every 5 minutes, if `APEX_SERIES` is set | `journalctl -u apex-record -n 20` |
| `apex-stocks` | weekdays 7:30 Toronto time, if Alpaca keys are set | `journalctl -u apex-stocks -n 50` |

Stop everything: `sudo systemctl disable --now apex-scan apex-record apex-stocks.timer`

Recordings are in `data/kalshi/captures`. Jobs refuse to start with less than 1 GB free, but a
recorder that is already running does not check again. Nothing here places orders.
