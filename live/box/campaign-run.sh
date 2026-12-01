#!/usr/bin/env bash
# The single systemd campaign process. Its Python runner calls train-run.sh directly.
source "${ZEROAD_LIVE_HOME:-/opt/zeroad-live}/box/lib.sh"
CONFIG=${1:?campaign-run.sh CONFIG run|resume}
MODE=${2:-run}
[[ $MODE =~ ^(run|resume)$ ]] || die "mode must be run or resume"
ETC=${ZEROAD_PILOT_ETC:-/etc/zeroad-live}
PY=(uv run --project "$REPO" --frozen --no-dev --extra train python -m agentenv_zeroad.train.campaign)
if [ "$DRY_RUN" = 1 ]; then
  say "+ source $ETC/vllm.env privately (VLLM_API_KEY, never printed)"
  run "${PY[@]}" "$MODE" --config "$CONFIG"
  say "+ finalize campaign upload; optional configured power-off after cleanup"
  exit 0
fi
set -a; source "$ETC/vllm.env"; set +a
MANUAL_STOP=0
finish_campaign() {
  rc=$?
  opts=(); [ "$MANUAL_STOP" = 0 ] || opts+=(--no-power-off)
  "${PY[@]}" finalize --config "$CONFIG" "${opts[@]}" || true
  exit "$rc"
}
trap 'MANUAL_STOP=1; exit 143' TERM INT
trap finish_campaign EXIT
EXTERNAL=$(uv run --project "$REPO" --frozen --no-dev --extra train python - "$CONFIG" <<'PY'
import sys
from pathlib import Path
from agentenv_zeroad.train.campaign_config import load_campaign
print(int(not load_campaign(Path(sys.argv[1])).analyst.model.startswith('local/')))
PY
)
owner=("${PY[@]}" "$MODE" --config "$CONFIG")
[ "$EXTERNAL" = 0 ] || owner=("$BOX_HOME/box/with-model.sh" "${owner[@]}")
"${owner[@]}"
