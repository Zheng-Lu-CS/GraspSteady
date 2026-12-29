set -eu
source env.sh
ckpt="$M/$1/update_200.pt"
while [ ! -s "$ckpt" ];do
  test ! -e "$1.exit" || exit 2
  sleep 8
done
CONFIG=large.yaml bash fixed.sh 2 low200 "$ckpt" "$M/low.json" >low200.log 2>&1 &
c1=$!
CONFIG=large.yaml bash fixed.sh 3 hard200 "$ckpt" "$M/high.json" >hard200.log 2>&1 &
c2=$!
wait $c1; wait $c2
