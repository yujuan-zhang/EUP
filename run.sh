#!/bin/zsh
# Production launcher for eup (used by launchd: ~/Library/LaunchAgents/com.stoichioomics.eup.plist)
cd "$(dirname "$0")"
export EUP_DEVICE=cpu
export MPLBACKEND=Agg
# One worker only: the 11 GB ESM2 model and the in-memory job status live in that process.
exec .venv/bin/gunicorn -w 1 -k gthread --threads 8 --timeout 600 \
     -b 127.0.0.1:5000 --access-logfile - app:app
