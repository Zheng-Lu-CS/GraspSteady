export F=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$F"
export B=$(realpath ../../..)
source ../1226_grasp_smoke/isaac_env.sh
export O=$B/outputs/dexfly/$(basename "$F") S=$B/dexfly-code/src/dexfly_training P=$B/outputs/dexfly/1228_f1_limits_smoke/anchored/prepared_tasks
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 GLOO_SOCKET_IFNAME=lo F1_BACKEND=gloo F1_SYNC_REFERENCE=1
