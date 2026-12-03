#!/usr/bin/env bash
# Kill processes matching $1 if available memory drops below $2 MB; log every 10 s.
pat=$1; floor=${2:-1000}; log=${3:-/dev/stdout}
while pgrep -f "$pat" > /dev/null; do
  avail=$(free -m | awk 'NR==2{print $7}')
  rss=$(ps -eo rss,args | grep "$pat" | grep -v "grep\|memguard\|uv run" | awk '{s+=$1} END{print int(s/1024)}')
  echo "$(date +%T) avail=${avail}MB rss=${rss}MB" >> "$log"
  if [ "$avail" -lt "$floor" ]; then
    echo "$(date +%T) KILL: avail ${avail}MB < ${floor}MB" >> "$log"; pkill -f "$pat"; exit 1
  fi
  sleep 10
done
