"""Run an isolated S10 SDK replay from the unpacked development directory.

The default performs the quick 10 s check at 4 ms. --full performs the
three 60 s runs. --verify only rechecks already recorded trajectories.
The SDK runner consumes local simulated states. It does not connect to DDS.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

def run(*args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([str(a) for a in args], check=True)

def verify_model(tag):
    path = Path("models") / (tag + ".onnx")
    metadata = json.loads(path.with_suffix(".json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["policy_sha256"]:
        raise ValueError("ONNX hash does not match its metadata")
    return path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="se56pf")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--build", action="store_true", help="build the local CPU and SDK runners")
    a = parser.parse_args()
    if not a.tag.isalnum() or not __debug__:
        parser.error("Use a local model name and leave Python assertions enabled")
    root = Path(__file__).resolve().parent
    os.chdir(root)
    model = verify_model(a.tag)
    os.environ.update(PYTHON=sys.executable, CUDA_VISIBLE_DEVICES="",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    if a.build:
        run("bash", "build.sh")
        run("bash", "build_runner.sh")
    sec, delays = (60, [0, 4, 8]) if a.full else (10, [4])
    record = Path("experiments/stage302/extended")
    out = Path("experiments/stage308") / f"{a.tag}-{sec}"
    if not a.verify:
        locations = [record / f"{a.tag}-{sec}-{delay}" for delay in delays]
        if any(p.exists() for p in (*locations, out)):
            parser.error("Replay directory exists. Use --verify or run in a clean copy.")
        for delay, path in zip(delays, locations):
            run(sys.executable, "-m", "s10.sdk_replay", "--policy", model, "--out", path,
                "--seconds", sec, "--delay-ms", delay, "--trace", "--extended")
    check = [sys.executable, "-m", "experiments.verify308", "--tag", a.tag,
             "--seconds", sec, "--delays", *delays]
    if not a.verify:
        run(*check)
    run(*check, "--verify")
    f = out / "comparison.csv"
    print("case,delay_ms,mean,min_1s,min_200ms,units,worst_joint_delta_Nm")
    with f.open() as stream:
        for r in csv.DictReader(stream):
            if r["actor"] != "candidate" or r["case"] == "idle":
                continue
            units = "rad/s" if "yaw" in r["case"] else "m/s"
            print(",".join((r["case"], r["delay_ms"],
                  *(f"{float(r[k]):.6f}" for k in ("mean", "min_1s", "min_200ms")),
                  units, f"{float(r['motor_delta']):.6f}")))
    print(f.resolve())

if __name__ == "__main__":
    main()

