set -e
source env.sh
export INIT=$K/train/update_1200.pt OFFSET=0
list=$A/manifest.json
cfg=single.yaml
n=155
cards=1
seed=42
export CUDA_VISIBLE_DEVICES=5
case $1 in
 single*) export PROBE=1; it=10;;
 dr*) cfg=dr.yaml;it=2;;
 part*) cfg=smoke200.yaml;list=$M/train4096.json;cards=4;n=1024;it=10;export CUDA_VISIBLE_DEVICES=4,5,6,7;;
 recover*) cfg=smoke200.yaml;list=$M/train4096.json;cards=4;n=1024;export CUDA_VISIBLE_DEVICES=4,5,6,7 OFFSET=$3 INIT=$M/$2/update_$3.pt;it=$((200-$3));seed=$4;;
 cont*) cfg=smoke200.yaml;list=$M/train4096.json;cards=4;n=1024;it=190;export CUDA_VISIBLE_DEVICES=4,5,6,7 OFFSET=10 INIT=$M/${2:-part}/update_10.pt;seed=5042;;
 *) exit 2;;
esac
test ! -e "$M/$1"
trap 'echo $? >"$1.exit"' EXIT
torchrun --standalone --nproc-per-node="$cards" train_entry.py --config "$cfg" --sequences "$list" --scene-allocation "$list" --num-envs "$n" --seed "$seed" --settings teacher_settings.json --output "$M/$1" --iterations "$it"
