"""Run CPU smoke checks and the formal GPU reproduction in fresh copies."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run(name, cwd, args, *, cuda=False, shim=True):
    stdout_path = OUT / "logs" / f"{name}.stdout.log"
    stderr_path = OUT / "logs" / f"{name}.stderr.log"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    env.pop("PYTHONPATH", None)
    pythonpath = [str(SCRIPTS / "windows_compat")] if shim and os.name == "nt" else []
    if cuda:
        if GPU_OVERLAY is not None:
            pythonpath.insert(0, str(GPU_OVERLAY))
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if pythonpath:
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    command = [sys.executable, *map(str, args)]
    record = dict(name=name, command=command, cwd=str(cwd), started=timestamp(),
                  device="cuda:0" if cuda else "cpu", stdout=str(stdout_path), stderr=str(stderr_path),
                  pythonpath=pythonpath, windows_resource_shim=shim and os.name == "nt")
    if name.startswith("gpu_repeat"):
        config = json.loads((cwd / "configs/cpu_rebuild.json").read_text(encoding="utf-8"))
        selected = json.loads((cwd / "audit/selection_coordination.json").read_text(encoding="utf-8"))
        record.update(seed=config["seed"], threads=config["threads"], model=selected["selected_tabm"],
                      training_spec=selected["models"][selected["selected_tabm"]]["training_spec"])
    print(f"{record['started']} {name}", flush=True)
    start = time.perf_counter()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr)
    record.update(ended=timestamp(), seconds=round(time.perf_counter()-start, 3),
                  exit_code=result.returncode, exit_status="PASS" if result.returncode == 0 else "FAIL")
    with (OUT / "run_summary.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{name} exit={result.returncode} wall={record['seconds']}s", flush=True)
    return result.returncode


def copy_project(name):
    return Path(shutil.copytree(BASELINE, WORK / name))


def smoke():
    project = copy_project("verify_work")
    commands = [
        ("environment_cpu", [SCRIPTS / "capture_environment.py", project, OUT / "environment.cpu.json"], True),
        ("integrity", ["run.py", "integrity"], False),
        ("tests_original", ["run.py", "test"], False),
        ("tests_windows", ["run.py", "test"], True),
    ]
    status = 0
    for name, command, shim in commands:
        rc = run(name, project, command, shim=shim)
        if name != "tests_original":
            status |= rc
    return status


def train():
    projects = []
    status = 0
    for index in (1, 2):
        name = f"gpu_repeat_{index:02}"
        project = copy_project(name)
        projects.append(project)
        command = [SCRIPTS / "gpu_check.py", "--root", project, "--out", OUT / name]
        if index == 1:
            command.append("--smoke")
        status |= run(name, project, command, cuda=True)
    if status:
        return status
    return run("compare_and_recommend_gpu", projects[0],
               [SCRIPTS / "compare_and_recommend.py", "--root", projects[0], "--baseline", BASELINE,
                "--checkpoint", OUT / "gpu_repeat_01/refit_gpu.pt",
                "--second-checkpoint", OUT / "gpu_repeat_02/refit_gpu.pt", "--out", OUT / "comparison"], cuda=True)


def restore():
    project = copy_project("restored_check")
    status = run("environment_gpu", project, [SCRIPTS / "capture_environment.py", project,
                                              OUT / "environment.gpu.json", "--device", "cuda"], cuda=True)
    for stage in ("replay", "verify", "guard-replay", "guard-verify"):
        status |= run("restore_gpu_" + stage, project,
                      [SCRIPTS / "restore_cuda.py", stage, project, OUT / "restore"], cuda=True)
    return status


if __name__ == "__main__":
    SCRIPTS = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["smoke", "train", "restore", "all"])
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-overlay", type=Path)
    args = parser.parse_args()
    BASELINE, WORK, OUT = (p.resolve() for p in (args.baseline, args.work, args.out))
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    GPU_OVERLAY = args.gpu_overlay.absolute() if args.gpu_overlay else None
    if GPU_OVERLAY is not None and not GPU_OVERLAY.is_dir():
        parser.error("--gpu-overlay must point to a directory")
    phases = {"smoke": smoke, "train": train, "restore": restore}
    if args.phase != "all":
        sys.exit(phases[args.phase]())
    codes = [phase() for phase in (smoke, train, restore)]
    sys.exit(int(any(codes)))
