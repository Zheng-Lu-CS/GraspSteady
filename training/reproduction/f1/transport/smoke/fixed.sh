set -e
source env.sh
export CUDA_VISIBLE_DEVICES=$1 CHECKPOINT=$3
name=$2
list=$4
n=$(python -c "import json;print(len(json.load(open('$list'))))")
cfg=masked.yaml
if [ "$list" = eval256.json ];then export ORIGINAL=1;cfg=original.yaml;fi
test ! -e "$M/$name"
trap 'echo $? >"$name.exit"' EXIT
time python -u fixed_entry.py --config "${CONFIG:-$cfg}" --sequences "$list" --scene-allocation "$list" --num-envs "$n" --seed 731 --settings teacher_settings.json --output "$M/$name" --iterations 0
