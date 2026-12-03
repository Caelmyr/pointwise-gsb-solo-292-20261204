#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "${1:-start}" in
  start) exec docker compose up --build -d --wait ;;
  stop) exec docker compose stop ;;
  status) exec docker compose ps ;;
  *) printf '%s\n' 'Usage: ./start.sh [start|stop|status]' >&2; exit 2 ;;
esac
