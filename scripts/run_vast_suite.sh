#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/venv/bin:$PATH"

mkdir -p /workspace/results/policies /workspace/data /workspace/outputs /root/.cache/huggingface
RC_FILE="/workspace/vast_suite.rc"
rm -f "$RC_FILE"

finish() {
  local rc=$?
  if [[ -d /workspace/results ]] && [[ -n "$(ls -A /workspace/results 2>/dev/null)" ]]; then
    tar -czf /workspace/results_bundle.tar.gz -C /workspace results 2>/dev/null || true
  fi
  echo "$rc" > "$RC_FILE"
  echo "=== [DONE] exit_code=$rc at $(date -u +%FT%TZ) ==="
}
trap finish EXIT

export MUJOCO_GL=egl
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

cd /workspace/blockmind-so101

echo "=== [STEP 0] Environment Check ($(date -u +%FT%TZ)) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "nproc=$(nproc) mem_gb=$(free -g | awk '/Mem:/{print $2}') disk_free=$(df -h /workspace | awk 'NR==2{print $4}')"
python3 - <<'PY'
import torch, mujoco, lerobot, cv2, av
from so101_blocks.sim import SimRobot
print(f"torch={torch.__version__} cuda={torch.version.cuda} avail={torch.cuda.is_available()} mujoco={mujoco.__version__} lerobot={lerobot.__version__}")
sim = SimRobot(["red", "blue"], mesh_collisions=False)
img = sim.render("wrist", 240, 320)
print("EGL render OK:", img.shape, img.dtype)
sim.close()
PY

if [[ "${SKIP_APPROACH2:-0}" != "1" ]]; then
  echo "=== [STEP 1] Approach 2 Suite: 50 & 200 agent demos, rot=0 & 1, 3 seeds ($(date -u +%FT%TZ)) ==="
  JOBS=$(( $(nproc) > 6 ? 6 : $(nproc) ))
  python3 scripts/bench_human_il.py \
    --demo-counts 50 200 \
    --rotations 0 1 \
    --seeds 3 \
    --trials 200 \
    --iters 6000 \
    --jobs "$JOBS" \
    --out /workspace/results/bc_agent_suite.json
  echo "=== [STEP 1 DONE] ($(date -u +%FT%TZ)) ==="
else
  echo "=== [STEP 1] Skipped (SKIP_APPROACH2=1) ==="
fi

SMOLVLA_EPISODES=${SMOLVLA_EPISODES:-50}
SMOLVLA_FPS=${SMOLVLA_FPS:-10}
SMOLVLA_SINGLE_MODE=${SMOLVLA_SINGLE_MODE:-0}
SMOLVLA_STEPS=${SMOLVLA_STEPS:-2000}
SMOLVLA_SAVE_FREQ=${SMOLVLA_SAVE_FREQ:-1000}
SMOLVLA_BS=${SMOLVLA_BS:-16}
SMOLVLA_EVAL_NA=${SMOLVLA_EVAL_NA:-15}
EVAL_MAX_STEPS=$(( 12 * SMOLVLA_FPS ))

GEN_EXTRA=()
DS_PREFIX="so101_agent_red_on_blue"
if [[ "$SMOLVLA_SINGLE_MODE" == "1" ]]; then
  GEN_EXTRA=(--single-mode)
  DS_PREFIX="so101_fps${SMOLVLA_FPS}_single"
fi

echo "=== [STEP 2a] Generate ${SMOLVLA_EPISODES} RGB demos (FPS=${SMOLVLA_FPS}, single_mode=${SMOLVLA_SINGLE_MODE}) ($(date -u +%FT%TZ)) ==="
rm -rf /workspace/data/${DS_PREFIX}_*
python3 scripts/gen_agent_rgb_demos.py \
  --episodes "$SMOLVLA_EPISODES" \
  --fps "$SMOLVLA_FPS" \
  --encoder-threads 4 \
  "${GEN_EXTRA[@]}" \
  --root /workspace/data \
  --name "$DS_PREFIX" \
  --seed 0
DATA_DIR=$(ls -dt /workspace/data/${DS_PREFIX}_* | head -n 1)
DS_NAME=$(basename "$DATA_DIR")
echo "DATA_DIR=$DATA_DIR DS_NAME=$DS_NAME"

echo "=== [STEP 2b] Probe SmolVLA precision & batch_size=${SMOLVLA_BS} ($(date -u +%FT%TZ)) ==="
COMMON_ARGS=(
  --policy.path=lerobot/smolvla_base
  --dataset.repo_id="local/${DS_NAME}"
  --dataset.root="${DATA_DIR}"
  '--rename_map={"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
  --policy.empty_cameras=1
  --policy.device=cuda
  --policy.push_to_hub=false
  --trackio.enable=false
  --num_workers=4
  --log_freq=1
  --env_eval_freq=0
)

probe_mode() {
  local mode="$1"
  local outdir="/workspace/outputs/probe_${mode}"
  rm -rf "$outdir"
  local extra=()
  if [[ "$mode" == "bf16" ]]; then
    extra=(--accelerator.mixed_precision=bf16)
  fi
  local t0=$(date +%s)
  if lerobot-train "${COMMON_ARGS[@]}" "${extra[@]}" --batch_size="$SMOLVLA_BS" --steps=5 --save_freq=0 --output_dir="$outdir" > "/workspace/probe_${mode}.log" 2>&1; then
    local t1=$(date +%s)
    echo "$((t1 - t0))"
  else
    echo "-1"
  fi
  rm -rf "$outdir"
}

EXTRA_FLAG=()
if [[ "${USE_BF16:-1}" == "1" ]]; then
  echo "Selected mode: bf16 (USE_BF16=1)"
  EXTRA_FLAG=(--accelerator.mixed_precision=bf16)
else
  T_DEF=$(probe_mode default)
  T_BF16=$(probe_mode bf16)
  echo "Probe wall_s: default=${T_DEF}s bf16=${T_BF16}s"
  if [[ "$T_DEF" -lt 0 && "$T_BF16" -lt 0 ]]; then
    echo "Both default and bf16 probes failed! Showing tail of probe logs:"
    tail -n 40 /workspace/probe_default.log || true
    tail -n 40 /workspace/probe_bf16.log || true
    exit 1
  elif [[ "$T_BF16" -ge 0 && ( "$T_DEF" -lt 0 || "$T_BF16" -lt "$T_DEF" ) ]]; then
    echo "Selected mode: bf16"
    EXTRA_FLAG=(--accelerator.mixed_precision=bf16)
  else
    echo "Selected mode: default"
  fi
fi

# OOM guard fallback chain: 96 -> 80 -> 64 -> 48 -> 32
if [[ "$SMOLVLA_BS" -gt 32 ]]; then
  BS_TRY="$SMOLVLA_BS"
  BS_OK=0
  SEEN=" "
  for cand in "$BS_TRY" 80 64 48 32; do
    if [[ "$cand" -gt "$BS_TRY" ]] || [[ "$SEEN" == *" ${cand} "* ]]; then
      continue
    fi
    SEEN="${SEEN}${cand} "
    if [[ "$cand" -eq 32 ]]; then
      SMOLVLA_BS=32
      echo "Falling back to batch_size=32"
      BS_OK=1
      break
    fi
    echo "=== [STEP 2b+] OOM probe at batch_size=${cand} ($(date -u +%FT%TZ)) ==="
    rm -rf /workspace/outputs/oom_probe
    if lerobot-train "${COMMON_ARGS[@]}" "${EXTRA_FLAG[@]}" --batch_size="$cand" --steps=3 --save_freq=0 --output_dir=/workspace/outputs/oom_probe > "/workspace/oom_probe_${cand}.log" 2>&1; then
      echo "OOM probe PASSED at batch_size=${cand}"
      SMOLVLA_BS="$cand"
      BS_OK=1
      rm -rf /workspace/outputs/oom_probe
      break
    else
      echo "OOM probe FAILED at batch_size=${cand}. Tail:"
      tail -n 12 "/workspace/oom_probe_${cand}.log" || true
      rm -rf /workspace/outputs/oom_probe
    fi
  done
  if [[ "$BS_OK" -ne 1 ]]; then
    echo "No batch size passed OOM probe"
    exit 1
  fi
fi

echo "=== [STEP 2c] Fine-tune SmolVLA ${SMOLVLA_STEPS} steps (bs=${SMOLVLA_BS}, save_freq=${SMOLVLA_SAVE_FREQ}) ($(date -u +%FT%TZ)) ==="
rm -rf /workspace/outputs/smolvla_sim
lerobot-train \
  "${COMMON_ARGS[@]}" \
  "${EXTRA_FLAG[@]}" \
  --batch_size="$SMOLVLA_BS" \
  --steps="$SMOLVLA_STEPS" \
  --save_freq="$SMOLVLA_SAVE_FREQ" \
  --log_freq=250 \
  --output_dir=/workspace/outputs/smolvla_sim
echo "=== [STEP 2c DONE] ($(date -u +%FT%TZ)) ==="

echo "=== [STEP 2d] Evaluate SmolVLA checkpoints (50 unseen layouts, FPS=${SMOLVLA_FPS}, max_steps=${EVAL_MAX_STEPS}) ($(date -u +%FT%TZ)) ==="
FINAL_NAME=$(printf "%06d" "$SMOLVLA_STEPS")
CKPT_ROOT="/workspace/outputs/smolvla_sim/checkpoints"
CKPT_LAST="${CKPT_ROOT}/last/pretrained_model"
if [[ ! -d "$CKPT_LAST" ]]; then
  CKPT_LAST="${CKPT_ROOT}/${FINAL_NAME}/pretrained_model"
fi

if [[ -d "$CKPT_ROOT" ]]; then
  for d in $(ls -1 "$CKPT_ROOT" | sort); do
    if [[ "$d" == "last" || "$d" == "$FINAL_NAME" ]]; then
      continue
    fi
    if [[ -d "${CKPT_ROOT}/${d}/pretrained_model" ]]; then
      echo "=== Evaluating intermediate checkpoint ${d} ==="
      python3 scripts/eval_smolvla_sim.py \
        --checkpoint "${CKPT_ROOT}/${d}/pretrained_model" \
        --episodes 50 --seed 999 --fps "$SMOLVLA_FPS" --img-h 240 --img-w 320 --max-steps "$EVAL_MAX_STEPS" \
        --out "/workspace/results/smolvla_ckpt_${d}.json" \
        --strip-out "/workspace/results/smolvla_rollout_${d}.png"
    fi
  done
fi

python3 scripts/eval_smolvla_sim.py \
  --checkpoint "$CKPT_LAST" \
  --episodes 50 --seed 999 --fps "$SMOLVLA_FPS" --img-h 240 --img-w 320 --max-steps "$EVAL_MAX_STEPS" \
  --out /workspace/results/smolvla_sim.json \
  --strip-out /workspace/results/smolvla_rollout.png

python3 scripts/eval_smolvla_sim.py \
  --checkpoint "$CKPT_LAST" \
  --n-action-steps "$SMOLVLA_EVAL_NA" \
  --episodes 50 --seed 999 --fps "$SMOLVLA_FPS" --img-h 240 --img-w 320 --max-steps "$EVAL_MAX_STEPS" \
  --out /workspace/results/smolvla_sim_na.json \
  --strip-out /workspace/results/smolvla_rollout_na.png

echo "=== [STEP 3] Bundle results ($(date -u +%FT%TZ)) ==="
if [[ -d results/policies ]]; then
  cp -f results/policies/human_*_s0.pt /workspace/results/policies/ 2>/dev/null || true
fi
tail -n 200 /workspace/vast_suite.log > /workspace/results/vast_suite_tail.txt 2>/dev/null || true
tar -czf /workspace/results_bundle.tar.gz -C /workspace results
ls -lh /workspace/results_bundle.tar.gz /workspace/results/
