set -e
source env.sh
export CONFIG=clean.yaml
base=$Q/1229_s2_transport_smoke
function no_dr {
 bash fixed.sh "$1" "$2" "$3" "$base/high.json" >"$2.log" 2>&1 &
}
no_dr 0 plainB "$K/train/update_1200.pt"
no_dr 1 plainOld "$base/recoverTail/update_200.pt"
no_dr 2 plain150 "$M/recover/update_150.pt"
wait
while ! test -s control.exit;do sleep 10;done
test "$(cat control.exit)" = 0
test "$(nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 200
no_dr 4 plainNew "$M/recoverTail/update_200.pt"
wait
