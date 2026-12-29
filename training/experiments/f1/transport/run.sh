set -e
source env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-0} CHECKPOINT=$B/outputs/dexfly/1228_f1_reward_b1200_formal/train/update_1200.pt
test ! -e "$Y/replay${1:?provide a new replay id}" || exit 2
trap 'echo $? >"run$1.exit"' EXIT
python -u entry.py --config "${CFG:-eval.yaml}" --sequences "$Y/manifest.json" --scene-allocation "$Y/manifest.json" --num-envs 155 --seed 731 --settings teacher_settings.json --output "$Y/replay$1" --iterations 0
