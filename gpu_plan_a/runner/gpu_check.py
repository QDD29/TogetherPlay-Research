"""One optional FP32 CUDA refit using a device-only adaptation of fit_one."""

import argparse
import difflib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from compare_and_recommend import FIELDS, difference, identity, read, state_difference
from gpu_runtime import setup_cuda


def adapt_fit(root, out):
    path = root / "src/togetherplay/experiment.py"
    before = identity(path)
    source = path.read_text(encoding="utf-8")
    changes = {
        "model(torch.from_numpy(np.ascontiguousarray(x[i:i+batch_size],dtype=np.float32))).numpy()":
            "model(torch.from_numpy(np.ascontiguousarray(x[i:i+batch_size],dtype=np.float32)).to(next(model.parameters()).device)).cpu().numpy()",
        "seed,threads,checkpoint):": "seed,threads,checkpoint,*,device):",
        "    opt=torch.optim.AdamW": "    model=model.to(device)\n    opt=torch.optim.AdamW",
        "xt=torch.from_numpy(x);yt=torch.from_numpy(y);wt=torch.from_numpy(weight);":
            "xt=torch.from_numpy(x).to(device);yt=torch.from_numpy(y).to(device);wt=torch.from_numpy(weight).to(device);",
        "losses=[];t=time.perf_counter()": "losses=[];torch.cuda.synchronize(device);t=time.perf_counter()",
        "idx=order[st:st+spec['batch_size']];":
            "idx=torch.as_tensor(order[st:st+spec['batch_size']],device=device);",
        "        train_seconds+=time.perf_counter()-t":
            "        torch.cuda.synchronize(device)\n        train_seconds+=time.perf_counter()-t",
        "state_dict=model.state_dict(),training_spec=spec":
            "state_dict={k:v.cpu() for k,v in model.state_dict().items()},training_spec=spec",
    }
    adapted = source
    for old, new in changes.items():
        assert adapted.count(old) == 1, f"Packaged GPU patch target changed: {old}"
        adapted = adapted.replace(old, new)
    path.write_text(adapted, encoding="utf-8", newline="\n")
    diff = difflib.unified_diff(source.splitlines(keepends=True), adapted.splitlines(keepends=True),
                                fromfile="original/experiment.py", tofile="gpu_check/experiment.py")
    (out / "gpu_experiment.diff").write_text("".join(diff), encoding="utf-8", newline="\n")
    return {"before": before, "after": identity(path)}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "out"):
        parser.add_argument("--" + option, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--smoke", action="store_true", help="Compare 256 CPU and GPU predictions before training")
    args = parser.parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "src"))
    from togetherplay.common import environment, seed_everything
    from togetherplay.data import Dataset
    from togetherplay.simulator import World

    cfg = read(root / "configs/cpu_rebuild.json")
    seed_everything(cfg["seed"], cfg["threads"])
    device = setup_cuda(torch)
    assert torch.cuda.is_available() and "sm_120" in torch.cuda.get_arch_list()
    operand = torch.ones((16, 16), device=device, requires_grad=True)
    value = (operand @ operand).sum()
    value.backward()
    torch.cuda.synchronize(device)
    assert value.item() == 4096 and operand.grad[0, 0].item() == 32
    report = dict(status="STARTED", device=str(device), environment=environment(),
                  torch_path=str(torch.__file__), cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device), capability=list(torch.cuda.get_device_capability(device)),
                  wheel_arches=torch.cuda.get_arch_list(), matmul_sum=value.item(),
                  matmul_grad=operand.grad[0, 0].item(), fp32_precision=torch.backends.cuda.matmul.fp32_precision,
                  cublas_workspace=":4096:8",
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  patch=adapt_fit(root, out))
    report["environment"]["device"] = str(device)
    write(out / "gpu_result.json", report)
    print(f"CUDA smoke passed on {report['gpu']}, {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    from togetherplay.experiment import fit_one, layout_of, load_model, predict

    selected = read(root / "audit/selection_coordination.json")
    name = selected["selected_tabm"]
    spec = selected["models"][name]["training_spec"]
    w = World(Dataset(), cfg)
    with np.load(root / "data/simulation/coordination/training.npz", allow_pickle=False) as training:
        valid = training["feedback_complete"]
        x = w.feature_matrix({key: training[key][valid] for key in FIELDS})
        y, weights = training["label"][valid], training["weight"][valid]
    with np.load(root / "data/simulation/coordination/validation.npz", allow_pickle=False) as validation:
        xv = w.feature_matrix({key: validation[key] for key in FIELDS})
        yv = validation["expected"]

    official_path = root / selected["models"][name]["checkpoint"]
    official = load_model(official_path)
    if args.smoke:
        cpu_pred = predict(official, xv[:256])
        official.to(device)
        smoke_gpu = predict(official, xv[:256])
        report["same_checkpoint_smoke_cpu_vs_gpu"] = difference(cpu_pred, smoke_gpu)
        np.savez_compressed(out / "same_checkpoint_smoke.npz", cpu=cpu_pred, gpu=smoke_gpu)
        print("Same-checkpoint smoke:", report["same_checkpoint_smoke_cpu_vs_gpu"], flush=True)
    else:
        official.to(device)
    torch.cuda.synchronize(device)
    inference_start = time.perf_counter()
    official_pred = predict(official, xv)
    torch.cuda.synchronize(device)
    report["delivered_checkpoint"] = identity(official_path)
    report["delivered_gpu_inference_seconds"] = time.perf_counter() - inference_start
    write(out / "gpu_result.json", report)
    del official, operand, value

    torch.cuda.reset_peak_memory_stats(device)
    output_checkpoint = out / "refit_gpu.pt"
    gpu_model, info = fit_one(name, spec, layout_of(w), x, y, weights, xv, yv, cfg["seed"],
                              cfg["threads"], output_checkpoint, device=device)
    gpu_pred = predict(gpu_model, xv)
    assert all(p.device == device and p.dtype == torch.float32 for p in gpu_model.parameters())
    gpu_cpu_state = torch.load(output_checkpoint, map_location="cpu", weights_only=True)
    delivered_state = torch.load(official_path, map_location="cpu", weights_only=True)
    with np.load(root / "audit/refit/validation_comparison.npz", allow_pickle=False) as archived:
        original_archived = archived["original"]
    np.savez_compressed(out / "gpu_validation.npz", refit_gpu=gpu_pred, delivered_gpu=official_pred,
                        delivered_archived=original_archived)
    report.update(status="PASS", seed=cfg["seed"], training_spec=spec, model=name,
                  training_rows=len(x), validation_rows=len(xv), training=info,
                  gpu_checkpoint=identity(output_checkpoint),
                  max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
                  refit_gpu_vs_delivered=difference(gpu_pred, official_pred),
                  refit_gpu_vs_archived=difference(gpu_pred, original_archived),
                  gpu_vs_delivered_parameters=state_difference(gpu_cpu_state["state_dict"], delivered_state["state_dict"]))
    write(out / "gpu_result.json", report)
    print("GPU refit completed:", {key: value for key, value in info.items() if key != "history"}, flush=True)


if __name__ == "__main__":
    main()
