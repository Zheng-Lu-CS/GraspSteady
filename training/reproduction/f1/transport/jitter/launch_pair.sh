set -e
cd "$(dirname "$0")"
source env.sh
v=$T/1229_s2_jitter_c_smoke
test "$(cat cal3.exit)" = 0
test -s "$M/calibration3/calibration.json"
test ! -e "$M/part";test ! -e "$Q/1229_s2_jitter_c_smoke/part"
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|awk '$1<200{n++}END{print n}')" = 8
git -C "$G" rev-parse HEAD >version.txt
cp version.txt "$v"
bash launch.sh B >launch.log 2>&1 &
t=$!
(cd "$v";bash launch.sh C >launch.log 2>&1) &
s=$!
bash monitor.sh 0 >monitor.log 2>&1 &
m=$!
(cd "$v";bash monitor.sh 4 >monitor.log 2>&1) &
n=$!
wait $t;wait $s;wait $m;wait $n
