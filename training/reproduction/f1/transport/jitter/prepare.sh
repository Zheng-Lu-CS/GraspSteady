set -e
cd "$(dirname "$0")"
source env.sh
weight=$(python - <<'PY'
import os,json
w=json.load(open(os.environ['M']+'/calibration3/calibration.json'))['weight']
assert 0<w<1
print(f'{w:.7f}')
PY
)
v=$T/1229_s2_jitter_c_smoke
cp {env.sh,train_entry.py,train_hook.py,teacher_settings.json,fixed.sh,fixed_entry.py,fixed.py,original.py,original.yaml,masked.yaml,eval256.json,smoke200.yaml,fixeddr.yaml,clean.yaml,signals.py,verify_baseline.py,launch.sh,monitor.sh,progress.py,progress.sh} "$v"
sed -i "/^transport:$/a\  jitter_weight: $weight" "$v/smoke200.yaml"
diff -u smoke200.yaml "$v/smoke200.yaml" || true
