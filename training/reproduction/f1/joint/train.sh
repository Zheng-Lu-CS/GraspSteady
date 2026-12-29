set -e
source env.sh
test ! -e "$O/train"
trap 'echo $? >train.exit' EXIT
echo $$ >train.pid
case $1 in
4) cfg=four.yaml; export CUDA_VISIBLE_DEVICES=0,1,2,3;;
8) cfg=eight.yaml; export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7;;
*) exit 2;;
esac
echo "$1" >cards
torchrun --standalone --nproc-per-node="$1" entry.py --config "$cfg" --sequences "$P/teacher_train.json" --settings teacher_settings.json --seed 42 --num-envs "$((4096/$1))" --output "$O/train" --iterations 1200 >train.log 2>&1
