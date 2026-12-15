"""Write cubes.pdf: paper cubes to print at 100 %, cut out, fold and glue. The second page has spares."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

RGB = dict(red="#e02020", green="#1f9d3a", blue="#1f55d6", yellow="#f7d012", purple="#9a3fc8")
W, H = 210, 297


def net(ax, x, y, s, col):
    """Cross of six faces; (x, y) is the lower left corner of the 4 s tall column's bounding box."""
    t = 0.26 * s
    cx = x + s
    faces = [(cx, y + i * s) for i in range(4)] + [(x, y + 2 * s), (x + 2 * s, y + 2 * s)]
    tab = lambda p: ax.add_patch(plt.Polygon(p, fc="#eeeeee", ec="black", lw=0.5))
    k = 0.18 * s
    for side, d in ((cx, -1), (cx + s, 1)):                      # tabs on both sides of the column
        for i in (0, 1, 3):
            a = y + i * s
            tab([(side, a), (side + d * t, a + k), (side + d * t, a + s - k), (side, a + s)])
    tab([(cx, y + 4 * s), (cx + k, y + 4 * s + t), (cx + s - k, y + 4 * s + t), (cx + s, y + 4 * s)])
    for fx, fy in faces:
        ax.add_patch(plt.Rectangle((fx, fy), s, s, fc=col, ec="black", lw=0.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mm", type=float, default=25)
    a = ap.parse_args()
    s = a.mm
    with PdfPages("cubes.pdf") as pdf:
        for page in ("red", "blue", "green", "yellow"), ("purple", "red", "blue", "green"):
            fig = plt.figure(figsize=(W / 25.4, H / 25.4))
            ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, W), ylim=(0, H)); ax.axis("off")
            ax.text(12, H - 14, f"Print at 100 % (actual size). Each face must measure {s:g} mm. Cut, fold on the black lines, glue the grey tabs inside.", fontsize=7.5)
            ax.text(12, H - 20, "Thick paper is best. Fill the cube with folded paper before closing it, so that the gripper cannot crush it.", fontsize=7.5)
            ax.plot([12, 112], [H - 27, H - 27], "k", lw=1); ax.text(114, H - 28, "100 mm", fontsize=7.5)
            for i, col in enumerate(page):
                net(ax, 18 + i % 2 * (3 * s + 16), 18 + i // 2 * 4.6 * s, s, RGB[col])
            pdf.savefig(fig); plt.close(fig)
    print("cubes.pdf written")


if __name__ == "__main__":
    main()
