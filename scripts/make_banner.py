"""Write media/banner.svg and media/stats.svg. Plain SVG with SMIL animation, so GitHub plays it."""
import json
from pathlib import Path

COL = dict(blue=("#79aaff", "#3f73e6", "#2c56b8"), green=("#6fdc84", "#2ea548", "#1f7a35"), red=("#ff8f88", "#e5484d", "#a92f34"),
           yellow=("#ffe27a", "#e8b931", "#a98415"), purple=("#d7a2f5", "#a35bd6", "#74389f"))
FONT = "font-family=\"Inter,'Segoe UI',Helvetica,Arial,sans-serif\""


def cube(x, y, s, c, begin, drop=240):
    """Isometric cube whose bottom corner is (x, y); it falls into place, waits, and the loop restarts."""
    t, l, r = COL[c]
    w, h = s * 0.866, s * 0.5
    top = f"M{x},{y - 2 * h - s}l{w},{h}l{-w},{h}l{-w},{-h}z"
    left = f"M{x - w},{y - h - s}l{w},{h}v{s}l{-w},{-h}z"
    right = f"M{x + w},{y - h - s}l{-w},{h}v{s}l{w},{-h}z"
    a, b = begin / 9, (begin + 0.55) / 9
    return (f'<g opacity="0"><path d="{top}" fill="{t}"/><path d="{left}" fill="{l}"/><path d="{right}" fill="{r}"/>'
            f'<animateTransform attributeName="transform" type="translate" dur="9s" repeatCount="indefinite" calcMode="spline" '
            f'keyTimes="0;{a:.3f};{b:.3f};0.95;1" keySplines="0 0 1 1;.5 0 .9 .6;0 0 1 1;0 0 1 1" values="0 {-drop};0 {-drop};0 0;0 0;0 0"/>'
            f'<animate attributeName="opacity" dur="9s" repeatCount="indefinite" keyTimes="0;{a:.3f};{a + 0.015:.3f};0.94;1" values="0;0;1;1;0"/></g>')


def banner():
    s, out = 46, []
    for i, c in enumerate(("blue", "green", "red")):
        out.append(cube(985, 268 - i * s, s, c, 0.4 + i * 1.1))
    out.append(cube(875, 285, s, "yellow", 3.8))
    out.append(cube(1095, 285, s, "purple", 4.5))
    grid = "".join(f'<path d="M{x},0V320" /><path d="M0,{x * 320 // 1200}H1200"/>' for x in range(0, 1201, 60))
    words = "".join(f'<tspan fill="{c}">{w}</tspan><tspan fill="#8b949e">{"  →  " if i < 2 else "  ↺"}</tspan>'
                    for i, (w, c) in enumerate((("look", "#79aaff"), ("plan", "#ffb86b"), ("act", "#6fdc84"))))
    Path("media/banner.svg").write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 320" role="img" aria-label="BlockMind: block stacking with the SO-101 robot arm">
<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0d1117"/><stop offset="1" stop-color="#1b2440"/></linearGradient>
<linearGradient id="t" x1="0" x2="1"><stop offset="0" stop-color="#79aaff"/><stop offset=".5" stop-color="#d7a2f5"/><stop offset="1" stop-color="#ff8f88"/>
<animate attributeName="x1" values="0;-1;0" dur="8s" repeatCount="indefinite"/><animate attributeName="x2" values="1;2;1" dur="8s" repeatCount="indefinite"/></linearGradient></defs>
<rect width="1200" height="320" rx="18" fill="url(#bg)"/><g stroke="#ffffff" stroke-opacity=".035">{grid}</g>
<ellipse cx="985" cy="262" rx="215" ry="42" fill="#000" opacity=".28"/>{"".join(out)}
<text x="70" y="140" {FONT} font-size="92" font-weight="800" letter-spacing="-3" fill="url(#t)">BlockMind</text>
<text x="74" y="190" {FONT} font-size="25" fill="#c9d1d9">Block stacking with a low-cost SO-101 robot arm</text>
<text x="74" y="224" {FONT} font-size="21" fill="#8b949e">Plans with zero training data. Learns from 50 demonstrations.</text>
<text x="74" y="272" {FONT} font-size="22" font-weight="600" xml:space="preserve">{words}</text></svg>''')


def stats():
    ag = json.load(open("results/agent.json"))
    s = {(r["blocks"], r["algorithm"]): r["expanded"] for r in json.load(open("results/search.json"))}
    closed = next(r for r in ag if r["disturbed"] and r["closed_loop"])
    blind = next(r for r in ag if r["disturbed"] and not r["closed_loop"])
    few = [100 * r["success"] / r["trials"] for r in json.load(open("results/self_improve.json")) if r["group"] == "random + rotation" and r["demos"] == 50]
    cards = [(f'{closed["success"]}/{closed["trials"]}', "tasks finished while", "someone moves the cubes", "#6fdc84"),
             (f'{blind["success"]}/{blind["trials"]}', "with the same planner", "but eyes closed", "#ff8f88"),
             (f'{s[(5, "UCS")] / s[(5, "A* + towers")]:.0f}×', "fewer states than", "uniform-cost search", "#79aaff"),
             (f'{sum(few) / len(few):.0f}%', "pick-and-place, learned", "from 50 demonstrations", "#d7a2f5")]
    out = ""
    for i, (big, a, b, c) in enumerate(cards):
        x = 10 + i * 297
        out += (f'<rect x="{x}" y="10" width="287" height="150" rx="14" fill="#161b22" stroke="#30363d"/><rect x="{x}" y="34" width="4" height="102" rx="2" fill="{c}"/>'
                f'<text x="{x + 26}" y="78" {FONT} font-size="46" font-weight="800" fill="{c}">{big}</text>'
                f'<text x="{x + 26}" y="112" {FONT} font-size="18" fill="#c9d1d9">{a}</text><text x="{x + 26}" y="136" {FONT} font-size="18" fill="#c9d1d9">{b}</text>')
    Path("media/stats.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1198 170" role="img" aria-label="Key results in simulation">{out}</svg>')


if __name__ == "__main__":
    Path("media").mkdir(exist_ok=True)
    banner()
    stats()
