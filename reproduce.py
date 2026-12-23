"""Run the original experiment and the second round, preserving existing results."""

from pathlib import Path
import argparse, os, subprocess, sys, json, shutil, datetime

root = Path(__file__).resolve().parent
code = json.loads((root / "inputs.json").read_text(encoding="utf8"))["project"]


def run(*args, seed=42, log=None):
    cmd = [sys.executable, "-u", *args]
    env = dict(
        os.environ, PYTHONUTF8="1", USE_TF="0", GRPO_SEED=str(seed), OPENBLAS_NUM_THREADS="1"
    )
    print("Running", *args, "seed", seed, flush=True)
    if log:
        with (root / log).open("w", encoding="utf8") as fp:
            rc = subprocess.run(
                cmd, cwd=root, env=env, stdout=fp, stderr=subprocess.STDOUT
            ).returncode
        if rc:
            raise SystemExit((root / log).read_text(encoding="utf8", errors="replace")[-2500:])
    else:
        subprocess.run(cmd, cwd=root, env=env, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--v2-only", action="store_true", help="Reuse previously generated baseline artifacts"
    )
    args = parser.parse_args()
    run("prepare.py", *(["--offline"] if args.offline else []))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for folder in ["results_v2"] if args.v2_only else ["results", "results_v2"]:
        if any((root / folder).iterdir()):
            shutil.copytree(root / folder, root / "history" / stamp / folder)
    seeds = [42, 43, 44] if code == "B2" else [42]
    for seed in seeds:
        if not args.v2_only:
            run(
                "run.py",
                seed=seed,
                log="results/" + ("run.log" if seed == 42 else f"seed{seed}.log"),
            )
        run(
            "run_v2.py",
            *([str(seed)] if code == "B2" else []),
            seed=seed,
            log=f"results_v2/{seed}.log" if code == "B2" else "results_v2/run.log",
        )
    run("analyze.py")


if __name__ == "__main__":
    main()
