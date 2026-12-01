#!/usr/bin/env bash
# One existing-box campaign owner; check and plan never start models or games.
source "${ZEROAD_LIVE_HOME:-/opt/zeroad-live}/box/lib.sh"
CMD=${1:-}; shift || true
CONFIG=${1:-}; shift || true
PY=(uv run --project "$REPO" --frozen --no-dev --extra train python -m agentenv_zeroad.train.campaign)
DEADLINE_FILE=${ZEROAD_DEADLINE_FILE:-${ZEROAD_PILOT_ETC:-/etc/zeroad-live}/deadline}
case $CMD in
  check|plan|status)
    [ -n "$CONFIG" ] || die "campaign.sh $CMD CONFIG"
    "${PY[@]}" "$CMD" --config "$CONFIG" "$@"
    ;;
  start)
    [ -n "$CONFIG" ] || die "campaign.sh start CONFIG --budget USD [--resume]"
    BUDGET= MODE=run
    while [ $# -gt 0 ]; do
      case $1 in
        --budget) BUDGET=${2:?--budget needs USD}; shift 2 ;;
        --resume) MODE=resume; shift ;;
        *) die "unknown argument: $1" ;;
      esac
    done
    [[ $BUDGET =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "an explicit --budget USD is required"
    for unit in zeroad-campaign zeroad-train zeroad-s2; do
      [ "$(active "$unit")" != active ] || die "$unit is running; stop it before starting the campaign"
    done
    [ -n "${ZEROAD_BOX_USD_PER_HOUR:-}" ] || die "this box has no configured hourly rate"
    if [ "$DRY_RUN" = 1 ]; then
      say "+ check config fingerprint, shared budget ceiling $BUDGET, box rate and existing deadline $DEADLINE_FILE"
      say "+ budget.sh check reserves both trained arms, evaluations, confirmation and completion"
    else
      [ -f "$DEADLINE_FILE" ] || die "no existing power-off deadline at $DEADLINE_FILE"
      OPTIONS=(); [ "$MODE" != resume ] || OPTIONS+=(--resume-estimate)
      eval "$("${PY[@]}" check --config "$CONFIG" --box-env "${OPTIONS[@]}")"
      [ "$BUDGET" = "$CAMPAIGN_BUDGET" ] || die "--budget must equal the campaign's explicit shared ceiling ($CAMPAIGN_BUDGET)"
      awk -v a="$CAMPAIGN_RATE" -v b="$ZEROAD_BOX_USD_PER_HOUR" 'BEGIN { d=a-b; if(d<0)d=-d; exit !(d<.005) }' || die "template hourly rate differs from box rate"
      [[ $(cat "$DEADLINE_FILE") =~ ^[0-9]+$ ]] || die "invalid deadline"
      left=$(awk -v d="$(cat "$DEADLINE_FILE")" -v n="${ZEROAD_NOW_EPOCH:-$(date +%s)}" 'BEGIN { print (d-n)/3600 }')
      awk -v l="$left" -v e="$CAMPAIGN_REMAINING_HOURS" 'BEGIN { exit !(l>=e) }' || die "existing deadline cannot reserve remaining campaign work"
      "$BOX_HOME/box/budget.sh" check --planned-hours "$CAMPAIGN_REMAINING_HOURS" --planned-usd "$CAMPAIGN_ANALYST_RESERVE" --budget "$BUDGET"
      for url in $CAMPAIGN_URLS; do curl -fsS "$url/health" >/dev/null || die "vLLM unavailable at $url"; done
    fi
    run systemd-run --unit zeroad-campaign --collect -p KillMode=control-group -p TimeoutStopSec=4200 \
      -p "After=network-online.target docker.service" -p "WorkingDirectory=$REPO" \
      "$BOX_HOME/box/campaign-run.sh" "$CONFIG" "$MODE"
    ;;
  stop)
    run systemctl stop zeroad-campaign
    ;;
  *) die "campaign.sh check|plan|status CONFIG | start CONFIG --budget USD [--resume] | stop" ;;
esac
