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

echo "=== [STEP 2a] Generate 50 agent-coded RGB demos ($(date -u +%FT%TZ)) ==="
rm -rf /workspace/data/so101_agent_red_on_blue_*
python3 scripts/gen_agent_rgb_demos.py \
  --episodes 50 \
  --root /workspace/data \
  --name so101_agent_red_on_blue \
  --seed 0
DATA_DIR=$(ls -dt /workspace/data/so101_agent_red_on_blue_* | head -n 1)
DS_NAME=$(basename "$DATA_DIR")
echo "DATA_DIR=$DATA_DIR DS_NAME=$DS_NAME"

echo "=== [STEP 2b] Probe SmolVLA precision & batch_size=16 ($(date -u +%FT%TZ)) ==="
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
  --batch_size=16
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
  if lerobot-train "${COMMON_ARGS[@]}" "${extra[@]}" --steps=5 --save_freq=0 --output_dir="$outdir" > "/workspace/probe_${mode}.log" 2>&1; then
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

echo "=== [STEP 2c] Fine-tune SmolVLA 2,000 steps ($(date -u +%FT%TZ)) ==="
rm -rf /workspace/outputs/smolvla_sim
lerobot-train \
  "${COMMON_ARGS[@]}" \
  "${EXTRA_FLAG[@]}" \
  --steps=2000 \
  --save_freq=1000 \
  --log_freq=100 \
  --output_dir=/workspace/outputs/smolvla_sim
echo "=== [STEP 2c DONE] ($(date -u +%FT%TZ)) ==="

echo "=== [STEP 2d] Evaluate SmolVLA checkpoints (50 unseen layouts each) ($(date -u +%FT%TZ)) ==="
CKPT_1K="/workspace/outputs/smolvla_sim/checkpoints/001000/pretrained_model"
CKPT_LAST="/workspace/outputs/smolvla_sim/checkpoints/last/pretrained_model"

if [[ -d "$CKPT_1K" ]]; then
  python3 scripts/eval_smolvla_sim.py \
    --checkpoint "$CKPT_1K" \
    --episodes 50 --seed 999 --fps 10 --img-h 240 --img-w 320 --max-steps 120 \
    --out /workspace/results/smolvla_sim_1k.json \
    --strip-out /workspace/results/smolvla_rollout_1k.png
fi

if [[ ! -d "$CKPT_LAST" ]]; then
  CKPT_LAST="/workspace/outputs/smolvla_sim/checkpoints/002000/pretrained_model"
fi
python3 scripts/eval_smolvla_sim.py \
  --checkpoint "$CKPT_LAST" \
  --episodes 50 --seed 999 --fps 10 --img-h 240 --img-w 320 --max-steps 120 \
  --out /workspace/results/smolvla_sim.json \
  --strip-out /workspace/results/smolvla_rollout.png

echo "=== [STEP 3] Bundle results ($(date -u +%FT%TZ)) ==="
if [[ -d results/policies ]]; then
  cp -f results/policies/human_*_s0.pt /workspace/results/policies/ 2>/dev/null || true
fi
tail -n 200 /workspace/vast_suite.log > /workspace/results/vast_suite_tail.txt 2>/dev/null || true
tar -czf /workspace/results_bundle.tar.gz -C /workspace results
ls -lh /workspace/results_bundle.tar.gz /workspace/results/
