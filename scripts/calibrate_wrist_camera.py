"""Calibrate the wrist camera and the joint zeros with a printed chessboard.

    python scripts/calibrate_wrist_camera.py --print-board     writes board.pdf; print at 100 %
    python scripts/calibrate_wrist_camera.py                   takes about 20 pictures and solves

Tape the board flat on the table about 20 cm in front of the base. Check one square with a
ruler: it should measure 18 mm. The arm moves slowly around the board.

No printer? Show board.pdf full screen on a tablet lying flat, measure one square with a ruler
and pass it, together with the height of the screen above the table:
    python scripts/calibrate_wrist_camera.py --square-mm 17.5 --thickness 0.0065
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.agent import LOOK
from so101_blocks.real.calibration import COLS, ROWS, SQUARE, Calibrator, find_corners
from so101_blocks.sim import JOINTS
from so101_blocks.skills import Skills


def board_pdf(path="board.pdf"):
    from PIL import Image, ImageDraw
    px = 600 / 25.4                                    # 600 dpi
    w, h, s = 297 * px, 210 * px, SQUARE * 1000 * px
    im = Image.new("L", (round(w), round(h)), 255)
    d = ImageDraw.Draw(im)
    x0, y0 = (w - (COLS + 1) * s) / 2, (h - (ROWS + 1) * s) / 2
    for i in range(COLS + 1):
        for j in range(ROWS + 1):
            if (i + j) % 2 == 0:
                d.rectangle([round(x0 + i * s), round(y0 + j * s), round(x0 + (i + 1) * s) - 1, round(y0 + (j + 1) * s) - 1], fill=0)
    im.save(path, resolution=600)
    print(f"saved {path}: A4 landscape, print at 100 %, squares must measure {1000 * SQUARE:.0f} mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print-board", action="store_true")
    ap.add_argument("--config", default="robot.json")
    ap.add_argument("--images", type=int, default=20)
    ap.add_argument("--thickness", type=float, default=0.0, help="height of the board above the table, metres")
    ap.add_argument("--square-mm", type=float, default=1000 * SQUARE, help="measured size of one square")
    a = ap.parse_args()
    if a.print_board:
        return board_pdf()
    from so101_blocks.real.so101_robot import RealRobot
    print("The arm will move. Keep one hand on the power switch and everything else out of reach.")
    if input("Type MOVE to continue: ") != "MOVE":
        return
    r = RealRobot([], a.config, live=True)
    sk, rng, J, C = Skills(r, speed=0.5), np.random.default_rng(0), [], []
    try:
        sk.move(sk._tucked(r.joints()[0], 0.05))
        tries = 0
        while len(J) < a.images and tries < 5 * a.images:
            tries += 1
            q = LOOK + np.r_[rng.uniform(-0.35, 0.35), rng.uniform(-0.3, 0.3, 2), rng.uniform(-0.5, 0.05), rng.uniform(-0.5, 0.5), 0]
            sk.move(q, settle=40)
            img, _ = r.capture("wrist")
            c = find_corners(img)
            print(f"picture {tries}: {'board found' if c is not None else 'no board'} ({len(J) + (c is not None)}/{a.images})")
            if c is not None:
                J.append(r.joints()); C.append(c)
        sk.move(sk._tucked(0.0, 0.05))
    finally:
        r.close()
    if len(J) < 10:
        sys.exit("too few pictures with the whole board: check the light and the board position")
    out = Calibrator(a.thickness, a.square_mm / 1000).solve(J, C)
    print(f"reprojection error {out['rms_px']:.2f} px (good: below 1.5)")
    print("joint zero errors (deg):", dict(zip(JOINTS[1:4], np.round(out["joint_error_deg"], 2))))
    if out["rms_px"] > 3:
        sys.exit("error too large, robot.json not changed")
    cfg = json.load(open(a.config))
    cfg["camera"] = out["camera"]
    off = cfg.setdefault("offset_deg", {})
    for j, e in zip(JOINTS[1:4], out["joint_error_deg"]):
        off[j] = off.get(j, 0.0) + e
    json.dump(cfg, open(a.config, "w"), indent=2)
    print("saved to", a.config)


if __name__ == "__main__":
    main()
