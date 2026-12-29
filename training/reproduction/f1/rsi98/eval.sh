set -e
source env.sh
export CHECKPOINT=$1 CUDA_VISIBLE_DEVICES=6
out=$O/$2
trap 'echo $? >"$2.exit"' EXIT
python -u entry.py --config eval.yaml --sequences $P/teacher_train.json --scene-allocation eval256.json --num-envs 256 --seed 731 --settings teacher_settings.json --output "$out" --iterations 0 >"$2.log" 2>&1
