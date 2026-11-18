"""Record the actual interpreter, dependencies, CPU features and memory scopes."""

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

import optuna
import psutil
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("project", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
args = parser.parse_args()
sys.path.insert(0, str(args.project.resolve() / "src"))
from togetherplay.common import environment, read_json, seed_everything

config = read_json(args.project / "configs/cpu_rebuild.json")
seed_everything(config["seed"], config["threads"])
info = environment()
memory = psutil.Process().memory_info()
info.update(device=args.device, python_executable=sys.executable, base_prefix=sys.base_prefix,
            seed=config["seed"], torch_module=str(torch.__file__), optuna=optuna.__version__,
            psutil=psutil.__version__, cuda_build=torch.version.cuda,
            torch_interop_threads=torch.get_num_interop_threads(),
            deterministic=torch.are_deterministic_algorithms_enabled(),
            current_rss_mib=memory.rss / 2**20,
            peak_rss_mib=info["max_rss_mib"], torch_build=torch.__config__.show())
info["installed"] = {distribution.metadata["Name"]: distribution.version for distribution in
                     reversed(list(importlib.metadata.distributions())) if distribution.metadata["Name"]}
if os.name == "nt":
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        info["cpu_name"] = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    wsl = subprocess.run(["wsl.exe", "--list", "--verbose"], capture_output=True)
    info["wsl"] = {"exit_code": wsl.returncode, "stdout": wsl.stdout.decode("utf-16-le", errors="replace").strip(),
                   "stderr": wsl.stderr.decode("utf-16-le", errors="replace").strip()}
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                          "--format=csv"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    info["nvidia_smi"] = {"exit_code": gpu.returncode, "stdout": gpu.stdout.strip(), "stderr": gpu.stderr.strip()}
args.output.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
