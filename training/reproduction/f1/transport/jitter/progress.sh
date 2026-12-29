set -e
source env.sh
x=$Q/1229_s2_control_b_smoke
y=$Q/1229_s2_jitter_c_smoke
for ((i=0;i<$1;i++));do
 if test -s "$x/$2" && test -s "$y/$2";then break;fi
 if grep -sE '^[1-9]' $T/1229_s2_{control_b,jitter_c}_smoke/{training,monitor,high*,low*,init*,raw*}.exit;then break;fi
 sleep 10
done
date
python progress.py $x $y
