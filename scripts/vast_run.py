#!/usr/bin/env python3
"""Safe Vast.ai orchestrator for the blockmind-so101 IL + SmolVLA benchmark suite.

Strictly enforces cost, bandwidth, reliability, and non-CN geolocation caps.
ALWAYS destroys ONLY the instance ID created by this script inside try/finally
and verifies deletion via the Vast.ai instances API.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API_BASE = "https://console.vast.ai/api/v0"
DEFAULT_IMAGE = "ghcr.io/thanhlamauto/blockmind-vast:latest"
DEFAULT_REPO = "https://github.com/thanhlamauto/blockmind-so101.git"
CREDIT_FLOOR = 1.00


def load_api_key() -> str:
    env_key = os.environ.get("VAST_API_KEY") or os.environ.get("VASTAI_API_KEY")
    if env_key:
        return env_key.strip()
    for p in ("~/.config/vastai/vast_api_key", "~/.vast_api_key"):
        fp = Path(p).expanduser()
        if fp.exists():
            return fp.read_text().strip()
    raise RuntimeError("No Vast.ai API key found in env or ~/.config/vastai/vast_api_key")


def api_call(key: str, method: str, path: str, body: dict | None = None, timeout: int = 30) -> dict:
    url = f"{API_BASE}{path}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Vast API {method} {path} HTTP {e.code}: {raw[:400]}") from e


def get_credit(key: str) -> float:
    d = api_call(key, "GET", "/users/current/")
    return float(d.get("credit", 0.0))


def is_safe_geo(geo: str) -> bool:
    g = str(geo or "").upper()
    return ("CN" not in g.replace(",", " ").split()) and ("CHINA" not in g)


def find_offers(key: str, exclude_ids: set[int], gpu_names: list[str], min_down: int = 2000, max_dn_cost: float = 0.008, max_up_cost: float = 0.010, disk_gb: int = 50) -> list[dict]:
    q = {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "num_gpus": {"eq": 1},
        "gpu_name": {"in": gpu_names},
        "reliability2": {"gte": 0.96},
        "inet_down": {"gte": min_down},
        "inet_down_cost": {"lte": max_dn_cost},
        "inet_up_cost": {"lte": max_up_cost},
        "disk_space": {"gte": disk_gb},
        "order": [["dph_total", "asc"]],
        "type": "on-demand",
        "limit": 30,
    }
    res = api_call(key, "POST", "/bundles/", q)
    offers = res.get("offers", [])
    out = []
    for o in offers:
        oid = int(o["id"])
        if oid in exclude_ids:
            continue
        if not is_safe_geo(o.get("geolocation", "")):
            continue
        if float(o.get("cpu_cores_effective", 0)) < 6:
            continue
        if float(o.get("cpu_ram", 0)) < 20000:
            continue
        if float(o.get("cuda_max_good", 0)) < 12.1:
            continue
        out.append(o)
    return out


def select_offers(key: str, exclude_ids: set[int], gpu_names: list[str], disk_gb: int = 50) -> list[dict]:
    tiers = [
        (2000, 0.008, 0.010),
        (1000, 0.008, 0.010),
        (1000, 0.012, 0.015),
    ]
    for min_down, dc, uc in tiers:
        offers = find_offers(key, exclude_ids, gpu_names=gpu_names, min_down=min_down, max_dn_cost=dc, max_up_cost=uc, disk_gb=disk_gb)
        if offers:
            print(f"[offers] Tier inet_down>={min_down} $/GB<={dc}/{uc}: {len(offers)} offers", flush=True)
            return offers
    return []


def list_instances(key: str) -> list[dict]:
    d = api_call(key, "GET", "/instances/")
    return d.get("instances", [])


def get_instance(key: str, inst_id: int) -> dict | None:
    for inst in list_instances(key):
        if int(inst.get("id", -1)) == int(inst_id):
            return inst
    return None


def destroy_instance(key: str, inst_id: int) -> None:
    print(f"[cleanup] Destroying owned instance {inst_id}...", flush=True)
    try:
        api_call(key, "DELETE", f"/instances/{inst_id}/")
    except Exception as e:
        print(f"[cleanup] DELETE warning: {e}", flush=True)
    for attempt in range(12):
        time.sleep(3)
        try:
            if get_instance(key, inst_id) is None:
                print(f"[cleanup] Verified instance {inst_id} deleted.", flush=True)
                return
        except Exception as e:
            print(f"[cleanup] verify warning ({attempt+1}): {e}", flush=True)
    raise RuntimeError(f"FAILED TO VERIFY DELETION of instance {inst_id}!")


def create_instance(key: str, offer: dict, image: str, disk_gb: int, label: str) -> int:
    oid = int(offer["id"])
    print(
        f"[rent] offer={oid} gpu={offer['gpu_name']} "
        f"dph_total=${offer['dph_total']:.3f}/hr "
        f"inet_down={offer['inet_down']:.0f}Mbps "
        f"inet_down_cost=${offer['inet_down_cost']:.4f}/GB "
        f"inet_up_cost=${offer['inet_up_cost']:.4f}/GB "
        f"rel={offer['reliability2']:.3f} geo={offer.get('geolocation')}",
        flush=True,
    )
    body = {
        "client_id": "me",
        "image": image,
        "disk": disk_gb,
        "label": label,
        "ssh": True,
        "direct": True,
        "onstart": "",
    }
    res = api_call(key, "PUT", f"/asks/{oid}/", body)
    if not res.get("success") or not res.get("new_contract"):
        raise RuntimeError(f"Failed to rent offer {oid}: {res}")
    inst_id = int(res["new_contract"])
    print(f"[rent] Created instance {inst_id}", flush=True)
    return inst_id


def ssh_base(host: str, port: int) -> list[str]:
    return [
        "ssh",
        "-p", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "-o", "LogLevel=ERROR",
        f"root@{host}",
    ]


def ssh_exec(host: str, port: int, cmd: str, timeout: int = 60, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ssh_base(host, port) + [cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def wait_for_ssh(key: str, inst_id: int, timeout_s: int = 240) -> tuple[str, int]:
    t0 = time.time()
    last_status = None
    while time.time() - t0 < timeout_s:
        inst = get_instance(key, inst_id)
        if inst is None:
            raise RuntimeError(f"Instance {inst_id} vanished during boot.")
        status = inst.get("actual_status") or inst.get("cur_state")
        if status != last_status:
            print(f"[boot] {inst_id} status={status} ({int(time.time()-t0)}s)", flush=True)
            last_status = status
        host = inst.get("ssh_host")
        port = inst.get("ssh_port")
        if status == "running" and host and port:
            try:
                r = ssh_exec(host, int(port), "echo SSH_READY", timeout=20, check=False)
                if r.returncode == 0 and "SSH_READY" in r.stdout:
                    print(f"[boot] SSH ready at root@{host}:{port} ({int(time.time()-t0)}s)", flush=True)
                    return host, int(port)
            except Exception:
                pass
        time.sleep(8)
    raise TimeoutError(f"SSH timeout after {timeout_s}s for instance {inst_id}")


def scp_download(host: str, port: int, remote_path: str, local_path: Path, timeout: int = 180) -> None:
    cmd = [
        "scp",
        "-P", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=15",
        "-o", "LogLevel=ERROR",
        f"root@{host}:{remote_path}",
        str(local_path),
    ]
    subprocess.run(cmd, check=True, timeout=timeout)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--branch", default="main")
    ap.add_argument("--disk", type=int, default=50)
    ap.add_argument("--label", default="blockmind_vla_il")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--poll-s", type=int, default=30)
    ap.add_argument("--max-wall-s", type=int, default=3600)
    ap.add_argument("--skip-approach2", action="store_true")
    ap.add_argument("--gpu", default="RTX 3090", help="comma-separated Vast.ai GPU names")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--single-mode", action="store_true")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--save-freq", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-na", type=int, default=15)
    args = ap.parse_args()
    gpu_names = [g.strip() for g in args.gpu.split(",") if g.strip()]

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    key = load_api_key()

    start_credit = get_credit(key)
    print(f"[credit] Starting balance: ${start_credit:.4f} (floor=${CREDIT_FLOOR:.2f})", flush=True)
    if start_credit < CREDIT_FLOOR:
        print("ABORT: live credit below CREDIT_FLOOR.", flush=True)
        return 2

    exclude_ids: set[int] = set()
    owned_id: int | None = None
    host: str = ""
    port: int = 0

    try:
        # Rent + verify SSH with exclude_ids retry
        for attempt in range(1, args.max_retries + 1):
            offers = select_offers(key, exclude_ids, gpu_names=gpu_names, disk_gb=args.disk)
            if not offers:
                raise RuntimeError("No safe RTX 3090/4090 offers match strict cost/bandwidth filters.")
            offer = offers[0]
            oid = int(offer["id"])
            try:
                owned_id = create_instance(key, offer, args.image, args.disk, args.label)
                host, port = wait_for_ssh(key, owned_id, timeout_s=240)
                break
            except Exception as e:
                print(f"[retry {attempt}/{args.max_retries}] Offer {oid} failed: {e}", flush=True)
                exclude_ids.add(oid)
                if owned_id is not None:
                    destroy_instance(key, owned_id)
                    owned_id = None
                if attempt == args.max_retries:
                    raise

        # Clone repo & launch detached suite
        envs = [
            f"SMOLVLA_EPISODES={args.episodes}",
            f"SMOLVLA_FPS={args.fps}",
            f"SMOLVLA_SINGLE_MODE={1 if args.single_mode else 0}",
            f"SMOLVLA_STEPS={args.steps}",
            f"SMOLVLA_SAVE_FREQ={args.save_freq}",
            f"SMOLVLA_BS={args.batch_size}",
            f"SMOLVLA_EVAL_NA={args.eval_na}",
        ]
        if args.skip_approach2:
            envs.append("SKIP_APPROACH2=1")
        env_prefix = " ".join(envs) + " "
        setup_cmd = (
            "set -euo pipefail; "
            "mkdir -p /workspace /root/.cache/huggingface; "
            "rm -rf /workspace/blockmind-so101; "
            f"git clone --depth 1 -b {args.branch} {args.repo} /workspace/blockmind-so101; "
            "bash -n /workspace/blockmind-so101/scripts/run_vast_suite.sh; "
            "chmod +x /workspace/blockmind-so101/scripts/run_vast_suite.sh; "
            "rm -f /workspace/vast_suite.rc /workspace/vast_suite.log; "
            f"{env_prefix}setsid bash /workspace/blockmind-so101/scripts/run_vast_suite.sh < /dev/null > /workspace/vast_suite.log 2>&1 & "
            "echo LAUNCHED_PID=$!"
        )
        r = ssh_exec(host, port, setup_cmd, timeout=120)
        print(f"[launch] {r.stdout.strip()}", flush=True)

        # Poll detached job with SSH reconnect tolerance
        t0 = time.time()
        last_line_count = 0
        last_credit_check = 0.0
        rc_val: int | None = None
        while time.time() - t0 < args.max_wall_s:
            time.sleep(args.poll_s)
            elapsed = int(time.time() - t0)
            try:
                chk = ssh_exec(
                    host,
                    port,
                    "wc -l < /workspace/vast_suite.log 2>/dev/null || echo 0; "
                    "if [ -f /workspace/vast_suite.rc ]; then echo __RC__=$(cat /workspace/vast_suite.rc); fi; "
                    "tail -n 5 /workspace/vast_suite.log 2>/dev/null || true",
                    timeout=30,
                    check=False,
                )
                if chk.returncode != 0:
                    print(f"[poll {elapsed}s] transient SSH rc={chk.returncode}", flush=True)
                    continue
                lines = [ln for ln in chk.stdout.splitlines() if ln.strip()]
                if lines:
                    try:
                        n_lines = int(lines[0])
                        rest = lines[1:]
                    except ValueError:
                        n_lines = last_line_count
                        rest = lines
                    for ln in rest:
                        if ln.startswith("__RC__="):
                            rc_val = int(ln.split("=", 1)[1].strip())
                    if n_lines != last_line_count:
                        last_line_count = n_lines
                        tail_preview = " | ".join(ln for ln in rest if not ln.startswith("__RC__="))[-240:]
                        print(f"[poll {elapsed}s lines={n_lines}] {tail_preview}", flush=True)
                    else:
                        print(f"[poll {elapsed}s lines={n_lines}] (running...)", flush=True)
            except Exception as e:
                print(f"[poll {elapsed}s] SSH reconnect needed: {e}", flush=True)
                try:
                    inst = get_instance(key, owned_id)
                    if inst and inst.get("ssh_host") and inst.get("ssh_port"):
                        host, port = inst["ssh_host"], int(inst["ssh_port"])
                except Exception:
                    pass
                continue

            if time.time() - last_credit_check >= 180:
                last_credit_check = time.time()
                try:
                    c = get_credit(key)
                    print(f"[credit] Live balance: ${c:.4f}", flush=True)
                except Exception as e:
                    print(f"[credit] check warn: {e}", flush=True)

            if rc_val is not None:
                print(f"[done] Remote suite finished with exit_code={rc_val} in {elapsed}s", flush=True)
                break

        if rc_val is None:
            raise TimeoutError(f"Remote suite did not finish within {args.max_wall_s}s")

        # Always download log; download bundle if present
        try:
            scp_download(host, port, "/workspace/vast_suite.log", out_dir / "vast_suite.log", timeout=120)
            print(f"[download] Saved {out_dir / 'vast_suite.log'}", flush=True)
        except Exception as e:
            print(f"[download] log warn: {e}", flush=True)

        if rc_val == 0:
            scp_download(host, port, "/workspace/results_bundle.tar.gz", out_dir / "results_bundle.tar.gz", timeout=300)
            print(f"[download] Saved {out_dir / 'results_bundle.tar.gz'}", flush=True)
            return 0
        print(f"[error] Remote suite exited non-zero ({rc_val}). Inspect {out_dir / 'vast_suite.log'}", flush=True)
        return rc_val

    finally:
        if owned_id is not None:
            destroy_instance(key, owned_id)
        try:
            end_credit = get_credit(key)
            print(f"[credit] Final balance: ${end_credit:.4f} (spent ~${start_credit - end_credit:.4f})", flush=True)
        except Exception as e:
            print(f"[credit] final check warn: {e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
