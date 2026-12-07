#!/bin/bash
# Installs the cron job of scripts/monthly_refresh.py: every weekday hour 00:17-14:17 UTC (outside trading hours).  Most runs find nothing to do
# and exit in a second; the first runs build the training history (a few hours, resumable); then once a month it retrains, checks, publishes
# and restarts the trader.  Log: /home/user/paper/refresh.log.   Remove:  crontab -l | grep -v monthly_refresh | crontab -
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-/home/user/venv/bin/python3}; PAPER_DIR=${PAPER_DIR:-/home/user/paper}; mkdir -p "$PAPER_DIR"
command -v crontab > /dev/null || { apt-get install -y -qq cron > /dev/null && systemctl enable --now cron; }
LINE="17 0-14 * * 1-5 cd $REPO && PAPER_DIR=$PAPER_DIR TZ=UTC $PY -W ignore scripts/monthly_refresh.py >> $PAPER_DIR/refresh.out 2>&1"
( crontab -l 2>/dev/null | grep -v 'scripts/monthly_refresh.py' || true; echo "$LINE" ) | crontab -
echo "installed:"; crontab -l | grep monthly_refresh
echo "box clock: $(date -u)   (cron hours are the box's local time: keep the box on UTC)"; [ "$(date +%z)" = "+0000" ] || echo "WARNING: the box is not on UTC; cron hours will be off"
