set -eo pipefail
source env.sh
trap 'echo $? > control.exit' EXIT
python verify_baseline.py > baseline_results.txt
test -s "$M/static.csv"
for k in b0 b1 old0 old1 bhold0 bhold1 oldhold0 oldhold1;do test "$(cat $k.exit)" = 0;done
for phase in part cont recover recoverTail;do
 case $phase in
 part) bash start.sh part >part.log 2>&1;;
 cont) bash start.sh cont >cont.log 2>&1;;
 recover) STOP=150 bash start.sh recover cont 20 9042 >recover.log 2>&1;;
 recoverTail) STOP=200 bash start.sh recoverTail recover 150 13042 >recoverTail.log 2>&1;;
 esac
done
