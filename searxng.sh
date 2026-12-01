#!/usr/bin/env bash
# Private web search for the agent: SearXNG in Docker, reachable only from this Mac.
#
#   ./searxng.sh start     # create/start the container and wait until it answers
#   ./searxng.sh status    # running? does a test query work?
#   ./searxng.sh stop | restart | logs
#
# SearXNG forwards queries to public search engines without cookies or tracking and returns
# JSON to the agent. Settings live in searxng/settings.yml (created on first start with a
# random secret key).
set -euo pipefail
cd "$(dirname "$0")"

NAME="ppt-searxng"
IMAGE="searxng/searxng:latest"
PORT=8888
URL="http://127.0.0.1:$PORT"

export PATH="$HOME/.docker/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"

say() { printf "\033[1;34m==> %s\033[0m\n" "$*"; }

need_docker() {
  if ! docker info >/dev/null 2>&1; then
    say "Starting Docker Desktop"
    open -a Docker
    for _ in $(seq 1 60); do docker info >/dev/null 2>&1 && return; sleep 2; done
    echo "Docker Desktop did not start" >&2; exit 1
  fi
}

write_settings() {
  [[ -s searxng/settings.yml ]] && return  # -s: a half-written empty file is replaced
  mkdir -p searxng
  cat >searxng/settings.yml <<EOF
use_default_settings: true
general:
  instance_name: "ppt-agent search"
  enable_metrics: false
server:
  secret_key: "$(openssl rand -hex 32)"
  limiter: false        # only this Mac can reach it
  image_proxy: false
  method: "GET"
search:
  safe_search: 0
  formats: [html, json]
outgoing:
  request_timeout: 6.0
  max_request_timeout: 12.0
# More web engines, so one engine blocking us ("too many requests") does not stop a deck.
# (Startpage stays off: it now asks for a captcha.)
engines:
  - name: bing
    disabled: false
  - name: yahoo
    disabled: false
  - name: mojeek
    disabled: false
    inactive: false
EOF
}

answers() { curl -s -m 15 "$URL/search?q=test&format=json" | grep -q '"results"'; }

start() {
  need_docker
  write_settings
  if [[ -z "$(docker ps -aq -f name="^${NAME}$")" ]]; then
    say "Creating $NAME"
    docker run -d --name "$NAME" --restart unless-stopped -p "127.0.0.1:$PORT:8080" \
      -v "$PWD/searxng:/etc/searxng" "$IMAGE" >/dev/null
  else
    docker start "$NAME" >/dev/null
  fi
  printf "waiting"
  for _ in $(seq 1 45); do
    if answers; then echo " ready on $URL"; return; fi
    printf "."; sleep 2
  done
  echo; echo "SearXNG did not answer; see ./searxng.sh logs" >&2; exit 1
}

case "${1:-status}" in
  start) start ;;
  stop) docker stop "$NAME" >/dev/null && echo stopped ;;
  restart) docker restart "$NAME" >/dev/null && start ;;
  logs) docker logs --tail 80 -f "$NAME" ;;
  status)
    docker ps -f name="^${NAME}$" --format '{{.Names}}  {{.Status}}  {{.Ports}}'
    if answers; then echo "search works: $URL"; else echo "search not answering"; fi ;;
  *) echo "usage: $0 start|stop|restart|status|logs" >&2; exit 2 ;;
esac
