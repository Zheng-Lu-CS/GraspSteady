set -e
source env.sh
export CHECKPOINT=$K/train/update_1200.pt CUDA_VISIBLE_DEVICES=0
python -c 'import json,os;json.dump(json.load(open(os.environ["M"]+"/train4096.json"))[:1024],open("cal.json","w"))'
sed '/^transport:$/a\  jitter_weight: 0.001' smoke200.yaml >cal.yaml
trap 'echo $? >cal3.exit' EXIT
python -u cal_entry.py --config cal.yaml --sequences cal.json --scene-allocation cal.json --num-envs 1024 --seed 42 --settings teacher_settings.json --output "$M/calibration3" --iterations 0
