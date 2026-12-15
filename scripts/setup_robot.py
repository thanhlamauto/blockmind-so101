"""Find the follower arm and write robot.json. Reads the motors only: nothing moves.

Every calibrated arm stores its calibration in its motors. This script reads it from each USB port
and compares it with the calibration files that LeRobot saved, which tells the arms apart.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def read_port(port):
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    bus = FeetechMotorsBus(port=port, motors={j: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, j in enumerate(JOINTS)})
    bus.connect(handshake=False)
    try:
        get = lambda name, j: int(bus.read(name, j, normalize=False, num_retry=2))
        cal = {j: (get("Homing_Offset", j), get("Min_Position_Limit", j), get("Max_Position_Limit", j)) for j in JOINTS}
        return cal, get("Present_Voltage", "shoulder_pan") / 10
    finally:
        bus.disconnect(disable_torque=False)


def saved():
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    for f in sorted(Path(HF_LEROBOT_CALIBRATION).glob("*/*/*.json")):
        try:
            c = json.load(open(f))
            yield f.parent.parent.name, f.parent.name, f.stem, {j: (c[j]["homing_offset"], c[j]["range_min"], c[j]["range_max"]) for j in JOINTS}
        except (KeyError, ValueError, TypeError):
            continue                       # another kind of robot


def match(cal, files):
    """Joints whose stored calibration equals each file. LeRobot itself asks for all six."""
    return sorted(((sum(cal[j] == c[j] for j in JOINTS), kind, name, i) for kind, name, i, c in files), reverse=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, help="index of the wrist camera")
    a = ap.parse_args()
    from serial.tools import list_ports
    ports = [p.device.replace("/dev/cu.", "/dev/tty.") for p in list_ports.comports() if "usb" in p.device.lower() or "ACM" in p.device]
    files, found = list(saved()), []
    print("USB ports:", ports or "none. Check the cable.")
    print("Saved calibrations:", [f"{k}/{n}/{i}" for k, n, i, _ in files] or "none")
    for p in ports:
        try:
            cal, volt = read_port(p)
        except Exception as e:
            print(f"{p}: no arm answers ({type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ''}). Is its power on?")
            continue
        best = match(cal, files)
        print(f"{p}: arm with {volt:.1f} V; best matches:", [f"{k}/{n}/{i} {s}/6 joints" for s, k, n, i in best[:3]])
        if best and best[0][0] == 6 and best[0][1] == "robots":
            found.append((p, best[0][3]))
    if len(found) != 1:
        sys.exit("\nCould not pick one calibrated follower automatically. Send this output, or fill in robot.json by hand.")
    out = ROOT / "robot.json"
    c = json.load(open(out if out.exists() else ROOT / "robot.example.json"))
    c["port"], c["id"] = found[0]
    if a.camera is not None:
        c["camera_index"] = a.camera
    json.dump(c, open(out, "w"), indent=2)
    print(f"\nWrote robot.json: port {c['port']}, id {c['id']}, wrist camera {c['camera_index']}")


if __name__ == "__main__":
    main()
