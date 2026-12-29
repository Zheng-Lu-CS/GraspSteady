set -eu
source env.sh
base=$Q/1229_s2_transport_smoke
s=$base/recoverTail/update_200.pt
b=$K/train/update_1200.pt
export CONFIG=fixeddr.yaml
function eval_s2 {
 SEED=$4 START=$5 bash fixed.sh $1 $2 "$3" "$base/high.json" >$2.log 2>&1 &
}
for i in 0 1;do
 seed=$((731+5000*i));gpu=$((i*4))
 eval_s2 $gpu b$i "$b" $seed 266
 eval_s2 $((gpu+1)) old$i "$s" $seed 266
 eval_s2 $((gpu+2)) bhold$i "$b" $seed 80
 eval_s2 $((gpu+3)) oldhold$i "$s" $seed 116
done
wait
