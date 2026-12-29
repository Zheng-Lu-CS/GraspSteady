set -e
source env.sh
for n in b0 b1 old0 old1 bhold0 bhold1 oldhold0 oldhold1;do
 while ! test -s "$n.exit";do sleep 5;done
 test "$(cat "$n.exit")" = 0 || exit 3
done
python verify_baseline.py
nvidia-smi --query-gpu=index,memory.used --format=csv
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|awk '$1<200{n++}END{print n}')" = 8
exec bash run_checks.sh
