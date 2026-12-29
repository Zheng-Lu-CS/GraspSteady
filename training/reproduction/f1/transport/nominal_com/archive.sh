set -e
source env.sh
dir=$G/training/reproduction/f1/transport/nominal_com
mkdir -p "$dir"
cp {launch_still,baselines,start,check_control,large_eval,run_checks,train_control,fixed,archive}.sh {train_hook,fixed,verify_baseline,static_check,still,still_entry}.py {fixeddr,smoke200}.yaml "$dir"
for f in env.sh train_entry.py teacher_settings.json monitor_eval.py fixed_entry.py original.py original.yaml masked.yaml eval256.json signals.py paired.py;do cmp -s "$f" "$dir/../smoke/$f" || cp "$f" "$dir";done
