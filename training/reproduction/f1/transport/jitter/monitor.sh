set -eo pipefail
source env.sh
trap 'echo $? >monitor.exit' EXIT
gpu=$1
base=$Q/1229_s2_transport_smoke
function pair {
 local key=$1 ck=$2 mode=$3
 for i in 0 1;do
  if test -s "$M/$key$i/grasp.json";then continue;fi
  SEED=$((731+5000*i)) CONFIG=fixeddr.yaml bash fixed.sh "$((gpu+i))" "$key$i" "$ck" "$base/$mode.json" >"$key$i.log" 2>&1 &
  children+=($!)
 done
 for pid in "${children[@]}";do wait "$pid";done
 children=()
}
if [ "$gpu" = 0 ];then
 pair init "$K/train/update_1200.pt" high
fi
for n in 50 100 150 200;do
 dir=recover
 if [ "$n" = 200 ];then dir=recoverTail;fi
 ck=$M/$dir/update_$n.pt
 while ! test -s "$ck";do
  if test -f training.exit;then exit 3;fi
  sleep 8
 done
 sleep 4
 pair "high${n}_" "$ck" high
done
pair low "$ck" low
bash fixed.sh "$gpu" raw200 "$ck" eval256.json >raw200.log 2>&1
