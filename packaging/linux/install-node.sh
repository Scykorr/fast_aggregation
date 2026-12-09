#!/bin/sh
# Узел fastagg на Linux. Ставит каталог, unit systemd и подключается к кластеру координатора.
set -eu
PREFIX=/opt/fastagg
DATA="${HOME}/.fast_aggregation"
PRINT=0
NO_SYSTEMD=0
START=0
HTTP_PORT=47011
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX=$2; shift 2 ;;
    --data) DATA=$2; shift 2 ;;
    --print) PRINT=1; shift ;;
    --no-systemd) NO_SYSTEMD=1; shift ;;
    --start) START=1; shift ;;
    --http-port) HTTP_PORT=$2; shift 2 ;;
    *) shift ;;
  esac
done
UNIT="[Unit]
Description=fastagg node
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=${PREFIX}/fastagg node --data-dir ${DATA} --http-port ${HTTP_PORT} --insecure-http --open --advertise 127.0.0.1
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
if [ ! -x "$PREFIX/fastagg" ]; then
  cat > "$PREFIX/fastagg" << EOF
#!/bin/sh
exec python3 -m fast_aggregation "\$@"
EOF
  chmod +x "$PREFIX/fastagg"
fi
printf '%s\n' "$UNIT" > "$PREFIX/fastagg-node.service"
if [ "$NO_SYSTEMD" = 0 ] && command -v systemctl >/dev/null 2>&1 && [ "$(id -u)" = 0 ]; then
  cp "$PREFIX/fastagg-node.service" /etc/systemd/system/fastagg-node.service
  systemctl daemon-reload
  systemctl enable --now fastagg-node.service
elif [ "$START" = 1 ]; then
  nohup "$PREFIX/fastagg" node --data-dir "$DATA" --http-port "$HTTP_PORT" --insecure-http --open --advertise 127.0.0.1 > "$PREFIX/node.log" 2>&1 &
  echo $! > "$PREFIX/fastagg-node.pid"
fi
