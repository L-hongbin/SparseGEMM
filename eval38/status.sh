cd "$(dirname "$0")"
date
for i in 0 1 2 3;do echo -n "gpu$i "; tail -1 run$i.log|cut -c1-100; tail -c 115 server$i.log; echo;done
tail -3 score.log lcb.log 2>/dev/null || tail -n3 score.log lcb.log
python - <<'PY'
import json
for m,d in json.load(open('summary.json')).items():
 print(m,[(k,r['generated'],r.get('score'),r.get('length')) for k,r in d.items() if r['generated']])
PY
