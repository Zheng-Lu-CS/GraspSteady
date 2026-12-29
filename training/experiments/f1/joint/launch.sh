set -e
source env.sh
test ! -e train.pid
nohup bash train.sh "$1" </dev/null >train.start 2>&1 &
sleep 2
test -s cards
nohup python -u watch.py </dev/null >watch.log 2>&1 &
echo $! >watch.pid
