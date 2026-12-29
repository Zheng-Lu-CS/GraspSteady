set -e
source env.sh
export CUDA_VISIBLE_DEVICES=$1 MODES="$3" CHECKPOINT=${4:-$K/train/update_1200.pt}
list=${5:-$A/manifest.json}
n=$(python -c "import json;print(len(json.load(open('$list'))))")
trap 'echo $? >"$2.exit"' EXIT
python -u entry.py --config "${CONFIG:-eval.yaml}" --sequences "$list" --scene-allocation "$list" --num-envs "$n" --seed 731 --settings teacher_settings.json --output "$M/$2" --iterations 0
