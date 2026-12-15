"""Suggest HSV ranges from a picture with one block of each colour.

    python scripts/tune_colors.py results/look/raw3.png --at red:310,200 --at sky:120,250

--at gives a colour and a pixel inside the block (any image viewer shows the coordinates). The
printed line goes into robot.json as "hsv". A picture next to the input shows what would be found.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def suggest(hsv, x, y, r=6):
    p = hsv[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3).astype(int)
    h = p[:, 0]
    if np.ptp(h) > 90:                                    # red sits on both ends of the hue circle
        h = np.where(h < 90, h + 180, h)
    lo, hi = int(np.median(h)) - 8, int(np.median(h)) + 8
    s, v = max(40, int(np.percentile(p[:, 1], 5) * 0.55)), max(30, int(np.percentile(p[:, 2], 5) * 0.4))
    parts = [(lo, hi)] if 0 <= lo and hi < 180 else [(0, hi % 180), (lo % 180, 179)]
    return [[[a, s, v], [b, 255, 255]] for a, b in parts]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--at", action="append", required=True)
    a = ap.parse_args()
    img = cv2.imread(a.image)
    hsv, out, show = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), {}, img // 3
    for item in a.at:
        name, xy = item.split(":")
        x, y = map(int, xy.split(","))
        out[name] = suggest(hsv, x, y)
        m = sum(cv2.inRange(hsv, np.array(lo), np.array(hi)) for lo, hi in out[name]) > 0
        show[m] = img[m]
    f = Path(a.image).with_suffix(".found.png")
    cv2.imwrite(str(f), show)
    print('"hsv":', json.dumps(out), "\ncheck", f)


if __name__ == "__main__":
    main()
