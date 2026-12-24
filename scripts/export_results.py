"""Write report/results.tex: every number in the report and the slides comes from results/*.json."""
import json
import subprocess
import sys
from pathlib import Path


def load(n):
    return json.load(open(Path("results") / n))


def main():
    m = {}
    s = {(r["blocks"], r["algorithm"]): r for r in load("search.json")}
    num = lambda x: f"{x:,.0f}".replace(",", "\\,") if x >= 100 else f"{x:.1f}"
    m["ucsFive"] = num(s[5, "UCS"]["expanded"])
    m["towFive"] = num(s[5, "A* + towers"]["expanded"])
    m["goalFive"] = num(s[5, "A* + goals"]["expanded"])
    m["speedup"] = f"{s[5, 'UCS']['expanded'] / s[5, 'A* + towers']['expanded']:.0f}"
    m["greedyRatio"] = f"{100 * (s[5, 'Greedy + towers']['cost_ratio'] - 1):.0f}"
    m["greedyOpt"] = str(s[5, "Greedy + towers"]["optimal"])
    m["bfsOpt"] = str(s[5, "BFS"]["optimal"])
    m["hmaxMs"] = f"{s[4, 'A* + h_max']['ms'] / 1000:.1f}"
    m["towMsFour"] = f"{s[4, 'A* + towers']['ms']:.0f}"
    names = {"BFS": "Breadth-first", "UCS": "Uniform-cost", "Greedy + towers": "Greedy, towers", "A* + goals": "A*, goal count",
             "A* + towers": "A*, towers", "A* + h_max": "A*, $h_{\\max}$", "A* + h_add": "A*, $h_{add}$"}
    rows = []
    for k, lab in names.items():
        cells = [lab]
        for n in (3, 4, 5):
            r = s.get((n, k))
            cells += [num(r["expanded"]), f"{r['ms']:,.0f}".replace(",", "\\,") if r["ms"] >= 10 else f"{r['ms']:.1f}", f"{r['optimal']}/{r['problems']}"] if r else ["--"] * 3
        rows.append(" & ".join(cells) + r" \\")
    m["searchRows"] = "\n".join(rows)
    c = {(r["slots"], r["method"]): r for r in load("csp.json")}
    rows = []
    for k in ("plain backtracking", "MRV", "forward checking", "MRV + forward checking"):
        cells = [k[0].upper() + k[1:] if k != "MRV" else k]
        for n in (4, 6, 7, 8, 9):
            med = c[n, k]["median_assignments"]
            cells.append(f"{c[n, k]['solved']} ({num(med) if med < 20000 else 'limit'})")
        rows.append(" & ".join(cells) + r" \\")
    m["cspRows"] = "\n".join(rows)
    for k, w in (("plain backtracking", "Plain"), ("forward checking", "Fc"), ("MRV", "Mrv"), ("MRV + forward checking", "Both")):
        m[f"csp{w}Nine"], m[f"csp{w}Med"] = str(c[9, k]["solved"]), num(c[9, k]["median_assignments"])
    a = {(r["disturbed"], r["closed_loop"]): r for r in load("agent.json")}
    for (d, cl), n in (((False, False), "agentCalmOpen"), ((False, True), "agentCalmClosed"), ((True, False), "agentDistOpen"), ((True, True), "agentDistClosed")):
        m[n] = str(a[d, cl]["success"])
        m[n + "CI"] = "{:.0f}--{:.0f}\\%".format(*(100 * x for x in a[d, cl]["ci95"]))
    a = {(r["disturbed"], r["closed_loop"]): r for r in load("agent_bars.json")}
    for (d, cl), n in (((False, False), "barCalmOpen"), ((False, True), "barCalmClosed"), ((True, False), "barDistOpen"), ((True, True), "barDistClosed")):
        m[n] = str(a[d, cl]["success"])
    o = load("open_loop_analysis.json")
    m["lucky"], m["neededWon"] = str(o["not needed, success"]), str(o["moved cube needed, success"])
    m["neededAll"] = str(o["moved cube needed, success"] + o["moved cube needed, failure"])
    p = load("perception.json")
    m["percMm"], m["percDeg"], m["percN"] = f"{p['median_mm']:.2f}", f"{p['p95_deg']:.1f}", str(p["cubes"])
    m["percMax"] = f"{p['max_mm']:.1f}"
    b = load("bc_data.json")
    g = lambda n, r, k="flow": next(q["success"] for q in b if q["demos"] == n and q["rotate"] == r and q["kind"] == k)
    for n, w in ((10, "Ten"), (25, "TwentyFive"), (50, "Fifty"), (100, "Hundred"), (200, "TwoHundred")):
        m["bc" + w], m["bcRot" + w] = str(g(n, False)), str(g(n, True))
    m["bcMse"] = str(g(200, False, "mse"))
    st = load("bc_steps.json")
    for q in st:
        if "cache" not in q:
            m["steps" + {1: "One", 2: "Two", 3: "Three", 5: "Five", 10: "Ten", 20: "Twenty"}[q["steps"]]] = f"{100 * q['success'] / q['trials']:.0f}"
        else:
            m[("linear" if q["forecast"] else "reuse") + {2: "Two", 5: "Five"}[q["cache"]]] = f"{100 * q['success'] / q['trials']:.0f}"
    for q in load("rl_test.json"):
        t = {"nominal": "Nom", "randomised": "Rand", "outside the training range": "Wide"}[q["test"]]
        m["rl" + ("None" if "none" in q["policy"] else "Dr") + t] = f"{100 * q['success'] / q['trials']:.0f}"
    r = load("rl_stress.json")
    for p, w in (("lift_none_s0", "None"), ("lift_random_s0", "Dr")):
        q = {(z["parameter"], z["value"]): 100 * z["success"] / z["trials"] for z in r if z["policy"] == p}
        m[f"rl{w}NoiseTen"], m[f"rl{w}NoiseTwenty"] = f"{q['noise', 0.01]:.0f}", f"{q['noise', 0.02]:.0f}"
    m["rlOtherMin"] = f"{min(100 * z['success'] / z['trials'] for z in r if z['parameter'] != 'noise'):.0f}"
    r = load("self_improve.json")
    for g, w in (("own failures", "Own"), ("random scenes", "Rnd"), ("random + rotation", "Rot")):
        for n in sorted({q["demos"] for q in r}):
            v = [100 * q["success"] / q["trials"] for q in r if q["group"] == g and q["demos"] == n]
            k = {25: "TwentyFive", 50: "Fifty", 75: "SeventyFive", 100: "Hundred"}[n]
            m[f"imp{w}{k}"] = f"{sum(v) / len(v):.0f}"
            m[f"imp{w}{k}Range"] = f"{min(v):.0f}--{max(v):.0f}"
    ll_path = Path("results/lowlevel_noise.json")
    if ll_path.exists():
        ll = {(q["controller"], q["noise_m"]): q for q in json.load(open(ll_path))}
        for ctrl, pre in (("ik", "ik"), ("il", "il")):
            for val, w in ((0.0, "Zero"), (0.005, "Five"), (0.01, "Ten"), (0.02, "Twenty")):
                q = ll[ctrl, val]
                m[f"{pre}Noise{w}"] = f"{100 * q['lift'] / q['trials']:.0f}"
        for val, w in ((0.0, "Zero"), (0.01, "Ten"), (0.02, "Twenty")):
            q = ll["il", val]
            m[f"ilPlace{w}"] = f"{100 * q['place'] / q['trials']:.0f}"
    hb_path = Path("results/bc_human.json")
    if hb_path.exists():
        runs = json.load(open(hb_path))["runs"]
        for kind, w in (("flow", "Flow"), ("mse", "Mse")):
            vals = [100 * q["success"] / q["trials"] for q in runs if q["kind"] == kind]
            if vals:
                m[f"human{w}Mean"] = f"{sum(vals) / len(vals):.0f}"
                m[f"human{w}Range"] = f"{min(vals):.0f}--{max(vals):.0f}"
    ba_path = Path("results/bc_agent_suite.json")
    if ba_path.exists():
        runs = json.load(open(ba_path))["runs"]
        for n, nw in ((50, "Fifty"), (200, "TwoHundred")):
            for rot, rw in ((False, "Raw"), (True, "Rot")):
                for kind, kw in (("flow", "Flow"), ("mse", "Mse")):
                    vals = [100 * q["success"] / q["trials"] for q in runs if q["demos"] == n and q["rotate"] == rot and q["kind"] == kind]
                    if vals:
                        m[f"agent{nw}{rw}{kw}"] = f"{sum(vals) / len(vals):.0f}"
    uc_path = Path("results/uncalib_il.json")
    if uc_path.exists():
        rows = json.load(open(uc_path))
        for b, bw in ((0.0, "Zero"), (2.0, "Two"), (5.0, "Five"), (8.0, "Eight")):
            for ctrl, cw in (("ik", "Ik"), ("flow_il", "Il")):
                vals = [100 * q["success"] / q["trials"] for q in rows if q["bias_deg"] == b and q["controller"] == ctrl]
                if vals:
                    m[f"uncalib{cw}{bw}"] = f"{sum(vals) / len(vals):.0f}"
    sv_path = Path("results/smolvla_200d_6k.json")
    if sv_path.exists():
        sv = json.load(open(sv_path))
        m["smolvlaBest"] = f"{sv['success']}/{sv['trials']}"
        m["smolvlaBestPct"] = f"{100 * sv['success'] / sv['trials']:.0f}"
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"], capture_output=True, text=True).stdout
    m["testCount"] = str(sum("::" in l for l in out.splitlines()))
    Path("report/results.tex").write_text("% Generated by scripts/export_results.py. Do not edit.\n" +
                                          "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")
    print({k: v for k, v in m.items() if "Rows" not in k})


if __name__ == "__main__":
    main()
