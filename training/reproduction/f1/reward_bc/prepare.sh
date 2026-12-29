set -eu
base=$(cd "$(dirname "$0")/.." && pwd)
dest=$1
mode=$2
case "$mode" in lift_bplus|lift_c) ;; *) exit 1;; esac
mkdir "$dest"
cp "$base"/rsi98/{entry.py,env.sh,eval.sh,eval.yaml,eval256.json,launch.sh,monitor.py,status,status.py,teacher_settings.json,train.sh,watch.py} "$dest/"
cp "$base"/reward_b/{four.yaml,evaluate.py} "$dest/"
grep -qx "object_reward_mode: lift_progress" "$dest/four.yaml"
sed -i "s/^object_reward_mode: lift_progress$/object_reward_mode: $mode/" "$dest/four.yaml"
if [ "$mode" = lift_bplus ]; then
  sed -i 's/DEVICES=4,5,6,7/DEVICES=0,1,2,3/' "$dest/train.sh"
  sed -i 's/DEVICES=6/DEVICES=2/' "$dest/eval.sh"
fi
