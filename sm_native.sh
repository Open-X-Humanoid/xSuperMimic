#!/usr/bin/env bash
# ==============================================================================
# SuperMimic Training Launcher (tmux-managed single/multi-GPU runs)
# ==============================================================================
# Each training runs in its own tmux session `sm-<timestamp>`, so SSH disconnects
# do not stop it. Logs and checkpoints are saved to:
#   logs/<experiment_name>/<YYYY-MM-DD_HH-MM-SS>_<motion>[_<run_name>]/
#
# Subcommands:
#   ./sm_native.sh train [launcher opts] [train.py opts]   Start training (DDP if multi-GPU)
#   ./sm_native.sh status                                  Show active runs, TB ports, GPU usage & ETA
#   ./sm_native.sh logs [run]                              Follow stdout.log (Ctrl+C only exits viewer)
#   ./sm_native.sh attach [run]                            Attach to training tmux session (Ctrl+B D detaches)
#   ./sm_native.sh stop [run] | --all                      Gracefully stop & save checkpoint
#   ./sm_native.sh tb [run...]                             Launch TensorBoard for existing runs/experiments
#   ./sm_native.sh run [--gpu N] [--robot R] <cmd...>      Run an arbitrary command on GPU N
#
# Launcher Options (for `train`):
#   --gpu N|N,M,...|all       GPU index(es) to use (default: $GPU or 0; `all` uses all GPUs via DDP)
#   -d, --detach              Start in background without attaching to tmux
#   --tb_port PORT            TensorBoard port on 127.0.0.1 (default: auto free port from 16006)
#   --no_tb                   Disable automatic TensorBoard startup
#
# Common `train.py` Options (forwarded after launcher options; run `python supermimic/train.py --help` for all):
#   --task NAME               Task config in supermimic/train_cfg.py (default: tiangong3_tracking)
#   --motion_dir PATH         Motion directory or single .npz file (default: data/motions)
#   --num_envs N              Parallel environments per GPU (default: 8192; lower to 2048/4096 if VRAM limited)
#   --iterations N            Total training iterations (default: 1050000)
#   --ckpt_every N            Save checkpoint every N iterations (default: 2000)
#   --resume PATH             Resume from a `last.pt` checkpoint or run directory
#   --experiment_name NAME    Subdirectory under logs/ (default: tiangong3_tracking)
#   --run_name NAME           Optional suffix appended to the run directory name
#   --dynamics NAME           Joint dynamics preset: `wide_dr` (default) or `identified`
#   --dr LIST                 Override DR terms: comma list of pd,push,mass,armature,joint_friction,delay,contact | all | none
#   --dr_curriculum A,B       DR curriculum start iterations (early terms at A, push/delay at B; `none` disables)
#   --seed N                  Random seed (default: 0)
#
# Configurable Environment Variables:
#   SM_PYTHON                 Python executable path (default: active python3 / python in PATH)
#   GPU                       Default GPU selection when --gpu is omitted (default: 0)
#   TB_PORT                   Default TensorBoard port for `./sm_native.sh tb`
#   SM_LOAD_WORKERS           Worker processes for parallel motion loading (default: min(16, cpus/4))
#   SM_REF_MOTION_GPU_GB      Offload reference motions to pinned CPU RAM above this GiB threshold (default: 8)
#   SM_REF_BODY_TABLE_GB      Use online FK instead of precomputed body table above this GiB threshold (default: 8)
#   SUPERMIMIC_TIANGONG3_EXPANDED_HAND_HULL=1
#                             Expand hand/wrist self-collision hulls by 1.5x
#   SM_NCCL_DEBUG             NCCL debug level for multi-GPU DDP (default: WARN)
#   NCCL_IB_DISABLE           Disable InfiniBand for single-node multi-GPU (default: 1)
#   OMP_NUM_THREADS           CPU threads per DDP rank (default: nproc / WORLD_SIZE)
#
# Tips:
#   - Ctrl+C once inside tmux stops after the current iteration and saves a checkpoint; twice quits immediately.
#   - View remote TensorBoard locally via SSH tunnel: ssh -p <port> -L 16006:127.0.0.1:16006 <host>
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")"
SELF=$(pwd)/$(basename "$0")
PY=${SM_PYTHON:-$(command -v python3 || command -v python || true)}
[ -x "$PY" ] || { echo "error: Python not found at $PY (set SM_PYTHON)" >&2; exit 1; }
export PATH="$(dirname "$PY"):$PATH" PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export WARP_CACHE_PATH=$(pwd)/.cache/warp TORCHINDUCTOR_CACHE_DIR=$(pwd)/.cache/inductor
# Isaac Lab caches remote assets under $TMPDIR/https and falls back to them when the server is unreachable.
mkdir -p "${TMPDIR:-/tmp}/https" && cp -rn .cache/remote_assets/. "${TMPDIR:-/tmp}/https/" 2>/dev/null || true

die() { echo "error: $*" >&2; exit 1; }

free_port() {
    local p=$1
    while (echo >"/dev/tcp/127.0.0.1/$p") 2>/dev/null; do p=$((p + 1)); done
    echo "$p"
}

# Log directory of a run: a log directory, a run directory's name or time stamp (prefix) under
# logs/<experiment>/, an experiment (logs/<experiment>), or an older run (logs/<run>).
run_dir() {
    local r=${1%/} d
    [ -n "$r" ] || return 1
    if [ -d "$r" ]; then echo "$r"; return; fi
    for d in logs/*/"$r"* logs/"$r"; do
        if [ -d "$d" ]; then echo "${d%/}"; return; fi
    done
    return 1
}

sessions() { tmux ls -F '#{session_name}' 2>/dev/null | grep '^sm-' | sed 's/^sm-//' || true; }

# Session of a running training (without sm-): its time stamp (or a prefix of it), log directory, or
# the name of an older run; without one, the only running training.
find_session() {
    local q=${1:-} s all hits=()
    all=$(sessions)
    [ -n "$all" ] || die "no training is running"
    if [ -z "$q" ]; then
        [ "$(echo "$all" | wc -l)" = 1 ] || die "several trainings are running; name one of:" $all
        echo "$all"; return
    fi
    q=$(basename "${q%/}"); q=${q#sm-}
    for s in $all; do
        if [ "$s" = "$q" ]; then echo "$s"; return; fi
        # a log directory's name starts with its run's time stamp
        if [[ $s == "$q"* ]] || [[ $s =~ ^[0-9]{4}(-[0-9]{2}){2}_[0-9]{2}(-[0-9]{2}){2}$ && $q == "${s}_"* ]]; then hits+=("$s"); fi
    done
    [ ${#hits[@]} -gt 0 ] || die "no running training matches $1 (./sm_native.sh status lists them)"
    [ ${#hits[@]} = 1 ] || die "$1 matches several trainings:" "${hits[@]}"
    echo "${hits[0]}"
}

# train.py processes of a session: started with --stamp <stamp>, or --log_dir logs/<run> by older versions
train_pids() { pgrep -f "supermimic/train.py (--stamp |--log_dir logs/)$1( |\$)" | paste -sd, || true; }

cmd_train() {
    local detach=0 a fwd=() stamp
    for a in "$@"; do
        case $a in
            -d | --detach) detach=1 ;;
            *) fwd+=("$a") ;;
        esac
    done
    while :; do
        stamp=$(date +%Y-%m-%d_%H-%M-%S)
        tmux has-session -t "=sm-$stamp" 2>/dev/null || break
        sleep 1
    done
    tmux new-session -d -s "sm-$stamp" -x 200 -y 50 "$(printf '%q ' env SM_PYTHON="$PY" SUPERMIMIC_TIANGONG3_EXPANDED_HAND_HULL="${SUPERMIMIC_TIANGONG3_EXPANDED_HAND_HULL:-}" SM_LOAD_WORKERS="${SM_LOAD_WORKERS:-}" SM_REF_MOTION_GPU_GB="${SM_REF_MOTION_GPU_GB:-}" "$SELF" _train "$stamp" "${fwd[@]}")"
    if [ $detach = 1 ] || ! [ -t 1 ]; then
        echo "Started tmux session sm-$stamp. ./sm_native.sh logs $stamp | attach $stamp | stop $stamp"
        return
    fi
    tmux attach -t "=sm-$stamp"
    local dir
    if tmux has-session -t "=sm-$stamp" 2>/dev/null; then
        echo "Detached; sm-$stamp keeps training. ./sm_native.sh logs $stamp | attach $stamp | stop $stamp"
    elif dir=$(run_dir "$stamp") && [ -f "$dir/stdout.log" ]; then
        tail -n 4 "$dir/stdout.log"
    fi
}

cmd__train() {  # body of the tmux session
    local stamp=$1; shift
    local gpu=${GPU:-0} tb_port="" no_tb=0 pass=()
    while [ $# -gt 0 ]; do
        case $1 in
            --gpu) gpu=$2; shift 2 ;;
            --tb_port) tb_port=$2; shift 2 ;;
            --no_tb) no_tb=1; shift ;;
            *) pass+=("$1"); shift ;;
        esac
    done
    # a leading name, as the run name of older versions, becomes the suffix of the log directory name
    if [ ${#pass[@]} -gt 0 ] && [[ ${pass[0]} != -* ]]; then pass=(--run_name "${pass[@]}"); fi
    [ "$gpu" = all ] && gpu=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)
    local gpus
    IFS=, read -ra gpus <<<"$gpu"
    unset SUPERMIMIC_TB_PORT SUPERMIMIC_TB_URL
    if [ $no_tb = 0 ]; then
        tb_port=${tb_port:-$(free_port 16006)}
        export SUPERMIMIC_TB_PORT=$tb_port SUPERMIMIC_TB_HOST=127.0.0.1 SUPERMIMIC_TB_URL="http://127.0.0.1:$tb_port"
    fi
    # This shell ignores Ctrl+C: if it ended first, tmux would close the session before train.py has
    # saved its checkpoint. train.py installs its own handler and starts and ends TensorBoard itself.
    trap '' INT
    echo "SuperMimic train: session sm-$stamp | GPU $gpu | TensorBoard ${SUPERMIMIC_TB_URL:-off}"
    echo "  Ctrl+C: stop after the current iteration and save a checkpoint; twice: quit at once | Ctrl+B then D: leave it running"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
    local cmd=("$PY" supermimic/train.py --stamp "$stamp" "${pass[@]}")
    if [ ${#gpus[@]} = 1 ]; then
        CUDA_VISIBLE_DEVICES=$gpu "${cmd[@]}"
        return
    fi
    # Silence verbose NCCL logs and limit per-rank CPU threads to avoid oversubscription when loading motions.
    export MASTER_ADDR=127.0.0.1 MASTER_PORT=$(free_port 29500) WORLD_SIZE=${#gpus[@]} NCCL_DEBUG=${SM_NCCL_DEBUG:-WARN}
    export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}" NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-0}" NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
    unset NCCL_ALGO || true
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(( $(nproc) / WORLD_SIZE > 0 ? $(nproc) / WORLD_SIZE : 1 ))}
    local r pids=()
    for r in $(seq 0 $((WORLD_SIZE - 1))); do
        CUDA_VISIBLE_DEVICES=${gpus[$r]} RANK=$r LOCAL_RANK=$r "${cmd[@]}" &
        pids+=($!)
    done
    # A rank that dies leaves the others blocked in a collective, so then all of them are killed.
    local ranks=("${pids[@]}") alive p st=0
    while [ ${#pids[@]} -gt 0 ] && [ $st = 0 ]; do
        sleep 2
        alive=()
        for p in "${pids[@]}"; do
            if kill -0 "$p" 2>/dev/null; then alive+=("$p"); else wait "$p" || st=$?; fi
        done
        pids=("${alive[@]}")
    done
    if [ $st != 0 ]; then
        echo "A training process exited with status $st; stopping all ranks (see rank*.log in the log directory)"
        pkill -KILL -f "supermimic/train.py --stamp $stamp( |\$)" || true
        wait "${ranks[@]}" 2>/dev/null || true
        return "$st"
    fi
}

progress() {  # one-line progress of a run from its log directory's CSV
    local csv=$1/train_log.csv total
    [ -f "$csv" ] || { echo "no progress yet"; return; }
    total=$(grep -o '"iterations": [0-9]*' "$1/args.json" | grep -o '[0-9]*$')
    tail -n 1 "$csv" | awk -F, -v total="$total" '$1 ~ /^[0-9]+$/ {
        eta = ($15 > 0) ? (total - $1) / $15 : 0
        printf "it %d/%d (%.0f%%) | ep_len %.0f | term %.0f%% | %.2f it/s | ETA %02d:%02d:%02d", $1, total, 100 * $1 / total, $12, 100 * $14, $15, eta / 3600, eta % 3600 / 60, eta % 60
        found = 1 } END { if (!found) printf "warming up" }'
}

cmd_status() {
    echo "== SuperMimic trainings"
    local s pid dir found=0
    for s in $(sessions); do
        found=1; pid=$(train_pids "$s")
        local rss="-" tb=""
        [ -n "$pid" ] && rss=$(ps -o rss= -p "$pid" | awk '{s += $1} END {printf "%.1f GB", s / 2^20}')
        dir=$(run_dir "$s") || dir=""
        [ -n "$dir" ] && tb=$(grep -o 'http://127.0.0.1:[0-9]*' "$dir/stdout.log" 2>/dev/null | tail -1 || true)
        echo "  sm-$s  pid ${pid:-none}  RAM $rss  ${tb:-no TensorBoard}"
        if [ -n "$dir" ]; then echo "      $dir"; echo "      $(progress "$dir")"; else echo "      starting"; fi
    done
    [ $found = 1 ] || echo "  none running"
    echo "== GPUs"
    local uuid idx used
    declare -A gpu_idx
    while IFS=', ' read -r idx uuid; do gpu_idx[$uuid]=$idx; done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
        awk -F', ' '{printf "  GPU %s (%s): %.1f / %.1f GB used, %s%% util\n", $1, $2, $3/1024, $4/1024, $5}'
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits | while IFS=', ' read -r uuid pid used; do
        printf "    GPU %s  pid %-8s %5s GB  %s\n" "${gpu_idx[$uuid]:-?}" "$pid" "$(awk -v u="$used" 'BEGIN { printf "%.1f", u / 1024 }')" \
            "$(ps -o args= -p "$pid" 2>/dev/null | cut -c1-80)"
    done
}

cmd_logs() {
    local s="" dir
    if [ $# = 0 ] || s=$(find_session "$1" 2>/dev/null); then
        s=${s:-$(find_session)}
        dir=$(run_dir "$s") && [ -f "$dir/stdout.log" ] || die "sm-$s has no log yet"
        echo "(Ctrl+C only stops viewing; training keeps running)"
        exec tail -n 60 -f "$dir/stdout.log"
    fi
    dir=$(run_dir "$1") && [ -f "$dir/stdout.log" ] || die "no running training or log matches $1"
    tail -n 60 "$dir/stdout.log"
}

cmd_attach() {
    local s
    s=$(find_session "${1:-}")
    exec tmux attach -t "=sm-$s"
}

cmd_stop() {
    local ss s pid
    if [ "${1:-}" = --all ]; then
        ss=$(sessions)
        [ -n "$ss" ] || { echo "nothing running"; return; }
    else
        ss=$(find_session "${1:-}")
    fi
    for s in $ss; do
        pid=$(train_pids "$s")
        echo "Stopping sm-$s ..."
        [ -n "$pid" ] && kill -INT ${pid//,/ }
    done
    for s in $ss; do
        for _ in $(seq 300); do tmux has-session -t "=sm-$s" 2>/dev/null || break; sleep 1; done
        if tmux has-session -t "=sm-$s" 2>/dev/null; then
            echo "sm-$s did not exit within 300 s; killing it"; tmux kill-session -t "=sm-$s"
        fi
        echo "sm-$s stopped"
    done
}

cmd_tb() {
    local port=${TB_PORT:-$(free_port 16006)} spec="" r d
    for r in "$@"; do
        d=$(run_dir "$r") || die "no run or experiment matches $r"
        [ -d "$d/tensorboard" ] && d=$d/tensorboard
        spec+="$(basename "${d%/tensorboard}"):$d,"
    done
    local logdir=(--logdir logs)
    [ -n "$spec" ] && logdir=(--logdir_spec "${spec%,}")
    echo "TensorBoard http://127.0.0.1:$port  (Ctrl+C closes it)"
    exec tensorboard "${logdir[@]}" --host 127.0.0.1 --port "$port"
}

cmd_run() {
    local gpu=${GPU:-0} robot=${SUPERMIMIC_ROBOT:-tiangong3}
    while [ $# -gt 0 ]; do
        case $1 in
            --gpu) gpu=$2; shift 2 ;;
            --robot) robot=$2; shift 2 ;;
            *) break ;;
        esac
    done
    [ $# -gt 0 ] || die "usage: ./sm_native.sh run [--gpu N] [--robot R] <command...>"
    CUDA_VISIBLE_DEVICES=$gpu SUPERMIMIC_ROBOT=$robot MUJOCO_GL=egl exec "$@"
}

usage() { awk 'NR>1 && /^#/{sub(/^# ?/,""); print; next} NR>1{exit}' "$0"; }

case ${1:-} in
    train | _train | status | logs | attach | stop | tb | run) c=$1; shift; "cmd_${c}" "$@" ;;
    -h | --help | help) usage; exit 0 ;;
    *) usage; exit 1 ;;
esac
