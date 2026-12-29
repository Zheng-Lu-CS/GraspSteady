set -eo pipefail
source env.sh
trap 'echo $? > training.exit' EXIT
case "$1" in
 B) export CUDA_VISIBLE_DEVICES=0,1,2,3;;
 C) export CUDA_VISIBLE_DEVICES=4,5,6,7;;
 *) exit 2;;
esac
function segment {
 local name=$1 steps=$2 seed=$3
 export OFFSET=$4 INIT=$5
 test ! -e "$M/$name"
 torchrun --standalone --nproc-per-node=4 train_entry.py --config smoke200.yaml --sequences "$M/train4096.json" --scene-allocation "$M/train4096.json" --num-envs 1024 --seed "$seed" --settings teacher_settings.json --output "$M/$name" --iterations "$steps" >"$name.log" 2>&1
}
segment part 10 42 0 "$K/train/update_1200.pt"
segment cont 10 5042 10 "$M/part/update_10.pt"
segment recover 130 9042 20 "$M/cont/update_20.pt"
segment recoverTail 50 13042 150 "$M/recover/update_150.pt"
