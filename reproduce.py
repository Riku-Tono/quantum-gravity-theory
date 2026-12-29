"""Check the distributed snapshot, or recompute its numerical results in a clean directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import venv

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"
TESTS = (
    "environment_bound/test_study.py", "path_exchange/test_model.py",
    "sigma_zero/test_sigma.py", "path_prediction/test_prediction.py",
    "calibration_spec/test_spec.py", "drift_study/test_drift.py",
    "l2_calibration/test_l2.py", "white_floor/test_floor.py",
)
MODULES = [test.split("/")[0] for test in TESTS]
# The ninth study has its own replay and uses saved fit coefficients.
KERNEL_TEST = "kernel_test/test_discrimination.py"
KERNEL_REPLAY = "kernel_test/replay.py --full"
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", PYTHONUTF8="1", PYTHONOPTIMIZE="", PYTHONPATH="")
REFERENCE = "reference/yy_tables.zip"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def integrity():
    manifest = ROOT / "SHA256SUMS"
    entries = manifest.read_text("utf-8").splitlines()
    for entry in entries:
        expected, path = entry.split("  ", 1)
        if digest(ROOT / path) != expected:
            raise SystemExit(f"SHA-256 mismatch: {path}. Use a fresh extraction.")
    print(f"SHA-256 OK ({len(entries)} files)", flush=True)


def setup():
    """Use the launching interpreter's pip to install into a dedicated venv."""
    if sys.version_info[:2] != (3, 14):
        raise SystemExit("Run --setup with CPython 3.14.")
    envdir = ROOT / ".venv-repro"
    py = envdir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        venv.EnvBuilder(with_pip=False).create(envdir)
    cmd = [sys.executable, "-m", "pip", "--disable-pip-version-check",
           "--python", str(py), "install", "--only-binary=:all:", "--no-deps",
           "-r", "requirements.txt"]
    if (ROOT / "wheels").is_dir():
        cmd.extend(["--no-index", "--find-links", "wheels"])
    subprocess.run(cmd, cwd=ROOT, env=ENV, creationflags=FLAGS, check=True)
    return py


def execute(python, folder, command):
    start = time.monotonic()
    print(f"> {command}", flush=True)
    log = folder / "run-logs" / (command.split()[0].replace("/", "-") + ".txt")
    args = [str(python), "-X", "utf8", "-B", "-u", *command.split()]
    result = subprocess.run(args, cwd=folder, env=ENV, creationflags=FLAGS,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if folder != STUDIES:
        log.write_bytes(result.stdout)
    if result.returncode or command in TESTS or command in (KERNEL_TEST, KERNEL_REPLAY):
        print(result.stdout.decode("utf-8", "replace").rstrip(), flush=True)
    result.check_returncode()
    print(f"OK {command} ({time.monotonic()-start:.1f} s)", flush=True)


def rebuild(python, destination, jobs):
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "run-logs").mkdir()
    print(f"Clean run: {destination}", flush=True)
    for module in MODULES:
        (destination / module).mkdir()
        for p in (STUDIES / module).glob("*.py"):
            shutil.copyfile(p, destination / module / p.name)
    (destination / "reference").mkdir()
    shutil.copyfile(STUDIES / REFERENCE, destination / REFERENCE)

    def sequence(commands):
        for cmd in commands:
            execute(python, destination, cmd)

    sequence([f"environment_bound/study.py --verify {REFERENCE}",
              "path_exchange/scan.py", "path_exchange/shield.py",
              "sigma_zero/run.py", "path_prediction/freeze.py",
              "path_prediction/validate.py", "path_prediction/drift.py"])
    # The three branches read the frozen prediction. They write disjoint files.
    branches = [
        [f"l2_calibration/draws.py --jobs {jobs}",
         f"l2_calibration/analyze.py --jobs {min(2, jobs)}", "l2_calibration/refine.py"],
        [f"drift_study/run.py all --jobs {jobs}", "drift_study/challenge.py"],
        ["path_exchange/verify.py", "calibration_spec/run.py", "calibration_spec/verify.py",
         "white_floor/run.py", "white_floor/verify.py"],
    ]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(sequence, branches))


def compare(a, b, where):
    if type(a) is type(b) and a == b:
        return
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for key in a:
            compare(a[key], b[key], f"{where}.{key}")
        return
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{where}[{i}]")
        return
    if type(a) is type(b) and type(a) in (str, float):
        try:
            if math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12):
                return
        except ValueError:
            pass
    raise ValueError(f"Difference at {where}: {str(a)[:120]} vs {str(b)[:120]}")


def check_results(folder):
    def files(base):
        return {p.relative_to(base) for mod in MODULES for p in (base / mod / "results").iterdir()
                if p.suffix in (".csv", ".json", ".sha256")}

    paths = files(STUDIES)
    if paths != files(folder):
        raise ValueError(f"Output set changed: {paths ^ files(folder)}")
    exact = 0
    for key in sorted(paths):
        ref, out = STUDIES / key, folder / key
        if digest(ref) == digest(out):
            exact += 1
            continue
        if key.suffix == ".csv":
            with ref.open(encoding="utf-8-sig", newline="") as a, out.open(encoding="utf-8-sig", newline="") as b:
                for i, (x, y) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True), 1):
                    compare(x, y, f"{key} row {i}")
        elif key.suffix == ".json":
            a, b = (json.loads(p.read_text("utf-8-sig")) for p in (ref, out))
            if key.as_posix() == "drift_study/results/summary.json":
                print("Runtime versions:", a.pop("versions"), b.pop("versions"))
            if key.as_posix() == "path_prediction/results/validation.json":
                # A regenerated lock may differ in line endings or last digits.
                for record, path in ((a, ref), (b, out)):
                    compare(record.pop("frozen_sha"), digest(path.with_name("locked.json")), key)
            compare(a, b, key)
        else:
            for path in (ref, out):
                compare(path.read_text("ascii").strip(), digest(path.with_name("locked.json")), key)
    print(f"Results OK: {len(paths)} files ({exact} byte-identical)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", help="create .venv-repro and install pinned wheels")
    parser.add_argument("--integrity-only", action="store_true", help="check SHA-256 without third-party packages")
    parser.add_argument("--full", action="store_true", help="rebuild studies 1-8 and run the study 9 replay")
    parser.add_argument("--out", type=Path, help="new directory for --full (default: recomputed-* under root)")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2, help="parallel branches and worker setting")
    args = parser.parse_args()
    if args.out and not args.full:
        parser.error("--out needs --full")
    if args.integrity_only and (args.full or args.setup):
        parser.error("--integrity-only does not install or simulate")
    start = time.monotonic()
    integrity()
    if args.integrity_only:
        return
    python = setup() if args.setup else Path(sys.executable)
    probe = "import sys,numpy,scipy; print(sys.version.split()[0], numpy.__version__, scipy.__version__)"
    subprocess.run([str(python), "-B", "-c", probe], env=ENV, creationflags=FLAGS, check=True)
    folder = STUDIES
    if args.full:
        folder = (args.out.resolve() if args.out else
                  Path(tempfile.mkdtemp(prefix="recomputed-", dir=ROOT)) / "study")
        rebuild(python, folder, args.jobs)
    for test in TESTS:
        execute(python, folder, test)
    if args.full:
        check_results(folder)
    # The replay stages a separate copy including the model comparison in docs/.
    # Its full mode already runs the kernel tests before and after regeneration.
    execute(python, STUDIES, KERNEL_REPLAY if args.full else KERNEL_TEST)
    print(f"PASS ({len(TESTS)+1} suites, {time.monotonic()-start:.1f} s)")


if __name__ == "__main__":
    main()
