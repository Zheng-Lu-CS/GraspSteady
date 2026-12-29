set -eu
source env.sh
python - <<'PY'
import json,os,pathlib
p=pathlib.Path(os.environ['Q'])/'1229_s2_transport_smoke/pool'
x=sorted(p.glob('[0-9]*.json'),key=lambda f:int(f.stem))
assert len(x)==2954
for i in range(4):
 json.dump(list(map(str,x[i::4])),open(f'still{i}.json','w'))
PY
for i in {0..7};do
 j=$((i%4)); k=$((731+i/4*5000)); n=$((739-j/2))
 sed "s/mini_batch_size: 1024/mini_batch_size: $n/" fixeddr.yaml >still$i.yaml
 (trap 'echo $? > still$i.exit' EXIT
 CUDA_VISIBLE_DEVICES=$i python -u still_entry.py --config still$i.yaml --sequences still$j.json --scene-allocation still$j.json --num-envs $n --seed $k --settings teacher_settings.json --output "$M/still$i" --iterations 0) >still$i.log 2>&1 &
done
wait
