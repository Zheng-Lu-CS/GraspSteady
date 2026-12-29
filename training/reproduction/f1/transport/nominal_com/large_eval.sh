set -e
source env.sh
trap 'echo $? > large.exit' EXIT
export CONFIG=fixeddr.yaml
d=$Q/1229_s2_transport_smoke
function pair_eval {
 for i in 0 1;do
  SEED=$((731+5000*i)) START=$4 bash fixed.sh $((2+i)) "$1$i" "$2" "$d/$3.json" >"$1$i.log" 2>&1 &
  pid[$i]=$!
 done
 wait ${pid[0]}; wait ${pid[1]}
}
pair_eval lowB "$K/train/update_1200.pt" low 266
pair_eval lowOld "$d/recoverTail/update_200.pt" low 266
for n in 50 100 150 200;do
 phase=recover
 if [ "$n" = 200 ];then phase=recoverTail;fi
 ck="$M/$phase/update_$n.pt"
 while ! test -s "$ck";do if test -f control.exit;then exit 2;fi; sleep 8;done
 pair_eval "new${n}_" "$ck" high 266
done
pair_eval lowNew "$ck" low 266
pair_eval newhold "$ck" high 116
