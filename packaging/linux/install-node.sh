#!/bin/sh
# Узел fastagg на Linux. Ставит каталог, unit systemd и подключается к кластеру координатора.
set -eu
PREFIX=/opt/fastagg
DATA="${HOME}/.fast_aggregation"
PRINT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX=$2; shift 2 ;;
    --data) DATA=$2; shift 2 ;;
    --print) PRINT=1; shift ;;
    *) shift ;;
  esac
done
UNIT="[Unit]
Description=fastagg node
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=${PREFIX}/fastagg node --data-dir ${DATA}
Restart=on-failure

[Install]
WantedBy=multi-user.target"
if [ "$PRINT" = 1 ]; then
  printf '%s\n' "$UNIT"
  exit 0
fi
mkdir -p "$PREFIX" "$DATA"
if [ -f ./fastagg ]; then
  cp ./fastagg "$PREFIX/fastagg"
  chmod +x "$PREFIX/fastagg"
fi
printf '%s\n' "$UNIT" > "$PREFIX/fastagg-node.service"
if command -v systemctl >/dev/null 2>&1; then
  cp "$PREFIX/fastagg-node.service" /etc/systemd/system/fastagg-node.service
  systemctl daemon-reload
  systemctl enable --now fastagg-node.service
fi
