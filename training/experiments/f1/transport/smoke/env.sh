cd "$(dirname "${BASH_SOURCE[0]}")"
export B=$(realpath ../../..)
source ../1226_grasp_smoke/isaac_env.sh
export G=$B/dexfly-code-stage2 S=$B/dexfly-code-stage2/src/dexfly_training R=$PWD Y=$B/outputs/dexfly/$(basename "$PWD") P=$B/outputs/dexfly/1228_f1_limits_smoke/anchored/prepared_tasks
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1
export PYTHONPATH="$G/src:$PYTHONPATH"
export T=$B/runtime/dexfly Q=$B/outputs/dexfly M=$Y L=$R
export K=$Q/1228_f1_reward_b1200_formal A=$Q/1229_stage2_transport_smoke
export F1_BACKEND=gloo GLOO_SOCKET_IFNAME=lo NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
