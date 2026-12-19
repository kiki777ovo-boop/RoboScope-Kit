set -eu
lab=$(cd "$(dirname "$0")" && pwd)
cd "$lab/.."
. ./env
cmp base/examples/xvla/xvla_lerobot_policy.py "$lab/xvla_lerobot_policy.py"
cmp v4kit/examples/xvla/xvla_lerobot_policy.py "$lab/xvla_lerobot_policy.py"
cd "$ROOT"
for key in both fix stock; do
  v=v4kit; adapter=xvla_lerobot_policy
  case "$key" in stock) v=base;;fix) adapter=direct;;esac
  if [ -s "$lab/reverse/$key/result.json" ];then continue;fi
  echo "start $key $(date -Iseconds)"
  (
    export V=$v
    . ./simenv
    export MPLCONFIGDIR=$SIM/cache/mpl TMPDIR=$(mktemp -d /tmp/rs.XXXXXX) PYTHONUNBUFFERED=1
    python -m roboscope_kit eval libero_pro_2 libero_spatial --policy "V=$v bash $lab/policy $adapter" --runtime "$SIM/runtime" --checkpoint "$ROOT/pinned" --videos none --eval-mode strict --run-cache off --output-dir "$lab/reverse/$key" --tasks 0-BASE,8-BASE,0-S01,8-S01,0-D01,8-D01 --episodes 10 --concurrency 12 --replicas 4 --json
  ) >"$lab/reverse/$key.log" 2>&1 || { tail -15 "$lab/reverse/$key.log";exit 1; }
  python -c 'import json,sys;r=json.load(open(sys.argv[1]))["result"];print(r["episodes"],r["successes"]);assert r["episodes"]==60 and r["state"]=="complete"' "$lab/reverse/$key/result.json"
done
echo "done $(date -Iseconds)"
