#!/bin/bash
# One command per step on the real arm. Everything printed is also kept in results/robot_log.txt.
#   bash robot.sh setup | 1 | 2 | 3 | calibrate | 4 | 5 | 6 | plan | stack
cd "$(dirname "$0")" || exit 1
export BLOCK_MM=${BLOCK_MM:-75,25,14.8}
BARS=${BARS:-red,green,yellow,sky}
GOAL=${GOAL:-sky,yellow,green,red}
mkdir -p results/look
step=$1; shift
case "$step" in
  setup)     cmd=(scripts/setup_robot.py --camera "${CAMERA:-0}") ;;
  calibrate) cmd=(scripts/calibrate_wrist_camera.py) ;;
  5)         cmd=(scripts/real_check.py 5 --cubes "$BARS") ;;
  1|2|3|4|6) cmd=(scripts/real_check.py "$step") ;;
  plan)      cmd=(scripts/run_task.py --real --goal "$GOAL") ;;
  stack)     cmd=(scripts/run_task.py --real --live --goal "$GOAL") ;;
  *)         sed -n 2,3p "$0"; exit 1 ;;
esac
{ echo; echo "=== $(date '+%H:%M:%S') ${cmd[*]} $* (BLOCK_MM=$BLOCK_MM)"; } >> results/robot_log.txt
python -u "${cmd[@]}" "$@" 2>&1 | tee -a results/robot_log.txt
