set -e
source env.sh
test "$(cat $1.exit)" = 0
ckpt=$M/$1/update_200.pt
export EXPECTED=200
pids=()
for pair in '4 teacher' '5 open' '6 drop116' '7 drop236';do
 read gpu mode <<<"$pair"
 bash eval.sh $gpu "cf_$mode" "$mode" "$ckpt" >cf_$mode.log 2>&1 &
 pids+=($!)
done
for pid in "${pids[@]}";do wait $pid;done
bash eval.sh 4 cf_squeeze squeeze "$ckpt" >cf_squeeze.log 2>&1 &
pid=$!
bash eval.sh 5 cf_freeze freeze "$ckpt" >cf_freeze.log 2>&1 &
pid2=$!
bash aux_eval.sh 6 fullview200 eval "$ckpt" >fullview200.log 2>&1 &
pid3=$!
bash aux_eval.sh 7 drview200 fixeddr "$ckpt" >drview200.log 2>&1 &
pid4=$!
wait $pid;wait $pid2;wait $pid3;wait $pid4
