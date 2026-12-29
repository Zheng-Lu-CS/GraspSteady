set -e
cd "$(dirname "$0")"
bash train_control.sh >train_control.log 2>&1 &
t=$!
bash check_control.sh >checks.log 2>&1 &
a=$!
bash large_eval.sh >large.log 2>&1 &
b=$!
wait $t;wait $a;wait $b
