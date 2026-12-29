set -e
source env.sh
trap 'echo $? > checks.exit' EXIT
b=$K/train/update_1200.pt
bash fixed.sh 0 raw0 "$b" eval256.json >raw0.log 2>&1 &
r=$!
bash fixed.sh 1 high0 "$b" "$A/manifest.json" >high0.log 2>&1 &
h=$!
wait $r; wait $h
python -u monitor_eval.py part 10
python -u monitor_eval.py cont 20
python -u monitor_eval.py recover 50 100 150
python -u monitor_eval.py recoverTail 200
