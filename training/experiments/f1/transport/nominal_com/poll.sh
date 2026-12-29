cd "$(dirname "$0")"
source env.sh
for j in $(seq 1 "$1");do
 if test -e control.exit || test -e "$M/$2" || grep -qsE '^[1-9]' *.exit;then break;fi
 sleep 10
done
python progress.py
