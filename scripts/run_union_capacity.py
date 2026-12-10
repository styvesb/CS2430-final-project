"""Run the two-policy sweep serially on one GPU, preserving each attempt."""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

MIB = 2**20


def run_capacity(root, slots):
    folder = root / f"slots{slots}"
    if folder.exists():
        return (folder / "complete.json").exists()
    print(f"Starting {slots} slots", flush=True)
    with (root / f"slots{slots}.log").open("x") as log, (
        root / f"slots{slots}_gpu.csv"
    ).open("x") as samples:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total",
             "--format=csv,nounits", "-lms", "500"], stdout=samples
        )
        try:
            result = subprocess.run(
                [sys.executable, "-u", "-m", "residency.live_predictor_benchmark",
                 "--slots", str(slots), "--output-dir", str(root)],
                stdout=log, stderr=subprocess.STDOUT
            )
        finally:
            monitor.terminate()
            monitor.wait()
    print(f"Finished {slots} slots, exit {result.returncode}", flush=True)
    return result.returncode == 0 and (folder / "complete.json").exists()


def memory_peak(root, slots):
    with (root / f"slots{slots}_gpu.csv").open() as f:
        rows = [(int(row[1]), int(row[2])) for row in list(csv.reader(f))[1:]
                if len(row) == 3 and row[1].strip().isdigit() and row[2].strip().isdigit()]
    return max(rows) if rows else (0, 0)


def decode_delta(root, slots):
    path = root / f"slots{slots}/measured.jsonl"
    if not (path.parent / "complete.json").exists():
        return None
    values = {"demand": [], "union_residual": []}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        values[row["policy"]].append(row["timing"]["amortized_decode_ms_per_token_after_first"])
    assert all(len(v) == 30 for v in values.values())
    return statistics.mean(values["union_residual"]) - statistics.mean(values["demand"])


def analyze(root):
    subprocess.run([sys.executable, "scripts/analyze_union_capacity.py", str(root)], check=True)


def running(pid):
    status = Path(f"/proc/{pid}/stat")
    try:
        return status.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def alignment_preflight(root, slots):
    # The BF16 bridge passes physical capacity as num_experts. Confirm the
    # installed kernel's limit with the actual 2048-slot failure first.
    signature = "padded_num_experts must be less than 1024"
    proof = root / "slots2048.log"
    if slots != 1024 or not proof.exists() or signature not in proof.read_text():
        return False
    folder = root / f"slots{slots}"
    if not folder.exists():
        folder.mkdir()
        (folder / "failure.json").write_text(json.dumps({
            "traceback": f"Preflight: {signature}. 1024 slots round to 1024. "
            "The same installed kernel rejected 2048 at startup. See slots2048.log",
            "startup_attempted": False,
        }, indent=2)+"\n")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--wait-pid", type=int, help="Wait for an already launched first capacity")
    parser.add_argument("--stop-sample-pid", type=int, help="Stop the inherited GPU sampler after the wait")
    args = parser.parse_args()
    if args.wait_pid:
        while running(args.wait_pid):
            time.sleep(3)
    if args.stop_sample_pid and running(args.stop_sample_pid):
        os.kill(args.stop_sample_pid, signal.SIGTERM)
    root = args.root
    manifest = json.loads((root / "manifest.json").read_text())
    tested = set(manifest["slots"])
    for slots in manifest["slots"]:
        constrained = alignment_preflight(root, slots)
        if constrained:
            tested.add(992)
            run_capacity(root, 992)
        else:
            run_capacity(root, slots)
        analyze(root)

    if decode_delta(root, 2048) is not None:
        peak, total = memory_peak(root, 2048)
        # Choose a 128-slot increment and leave at least 1.5 GiB above the
        # measured device peak plus the additional expert payload.
        extra = max(0, (total - peak - 1536) // (9 * 128) * 128)
        if peak and extra:
            candidate = min(6144, 2048 + extra)
            tested.add(candidate)
            run_capacity(root, candidate)
            analyze(root)
    stable = [n for n in tested if decode_delta(root, n) is not None]
    if stable:
        low = max(stable)
        above = [n for n in tested if n > low]
        if (root / "slots992").exists() and low < 992:
            above = [n for n in above if n <= 992]
        if above:
            high = min(above)
            while high - low > 32:
                candidate = ((low + high) // 64) * 32
                if not low < candidate < high:
                    break
                tested.add(candidate)
                if run_capacity(root, candidate):
                    low = candidate
                else:
                    high = candidate
                analyze(root)

    stable = sorted(n for n in tested if decode_delta(root, n) is not None)
    for a, b in zip(stable, stable[1:]):
        if b-a > 1 and decode_delta(root, a)*decode_delta(root, b) < 0:
            mid = (a+b)//2
            if mid not in tested:
                tested.add(mid)
                run_capacity(root, mid)
                analyze(root)
    (root / "sweep_complete.json").write_text(json.dumps({"attempted": sorted(tested)}, indent=2)+"\n")
    analyze(root)


if __name__ == "__main__":
    main()
