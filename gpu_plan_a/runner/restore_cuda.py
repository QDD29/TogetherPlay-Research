"""Replay restored checkpoints on CUDA and run the packaged independent audits."""

import argparse
import difflib
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

from gpu_runtime import neural_predict, setup_cuda


class CudaHGB:
    """Evaluate frozen numerical HistGradientBoosting trees on CUDA."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        trees = [stage[0] for stage in model._predictors]
        assert all(len(stage) == 1 for stage in model._predictors)
        assert all(not tree.nodes["is_categorical"].any() for tree in trees)
        self.depth = max(tree.get_max_depth() for tree in trees)
        self.count = len(trees)
        width = max(len(tree.nodes) for tree in trees)

        def bank(field, dtype):
            result = np.zeros((self.count, width), dtype=dtype)
            for index, tree in enumerate(trees):
                result[index, :len(tree.nodes)] = tree.nodes[field]
            return torch.from_numpy(result).to(device)

        self.feature = bank("feature_idx", np.int64)
        self.threshold = bank("num_threshold", np.float64)
        self.missing_left = bank("missing_go_to_left", bool)
        self.left = bank("left", np.int64)
        self.right = bank("right", np.int64)
        self.leaf = bank("is_leaf", bool)
        self.value = bank("value", np.float64)
        self.baseline = float(model._baseline_prediction.item())

    @torch.inference_mode()
    def predict(self, x):
        result = []
        tree = torch.arange(self.count, device=self.device)[:, None]
        for start in range(0, len(x), 2048):
            batch = torch.as_tensor(x[start:start + 2048], dtype=torch.float64, device=self.device)
            row = torch.arange(len(batch), device=self.device)
            node = torch.zeros((self.count, len(batch)), dtype=torch.long, device=self.device)
            for _ in range(self.depth):
                value = batch[row, self.feature[tree, node]]
                left = torch.where(value.isnan(), self.missing_left[tree, node],
                                   value <= self.threshold[tree, node])
                child = torch.where(left, self.left[tree, node], self.right[tree, node])
                node = torch.where(self.leaf[tree, node], node, child)
            assert bool(self.leaf[tree, node].all())
            prediction = self.value[tree, node].sum(0) + self.baseline
            result.append(prediction.float().cpu().numpy())
        return np.concatenate(result)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hgb_predict(model, x):
    bank = getattr(model, "_togetherplay_cuda_bank", None)
    if bank is None:
        bank = CudaHGB(model, DEVICE)
        model._togetherplay_cuda_bank = bank
    return bank.predict(x)


def predict(model, x, *, members=False, batch_size=4096):
    if isinstance(model, torch.nn.Module):
        return neural_predict(model, x, members=members, batch_size=batch_size)
    return hgb_predict(model, x)


def load_adapted(name, changes, bindings=None):
    path = ROOT / "scripts" / (name + ".py")
    original = path.read_bytes()
    source = original.decode("utf-8")
    adapted = source
    for before, after in changes.items():
        assert adapted.count(before) == 1, f"Packaged adaptation target changed: {before}"
        adapted = adapted.replace(before, after)
    implementation = {
        "path": str(path), "packaged_sha256": sha(original), "executed_sha256": sha(adapted.encode("utf-8"))
    }
    if changes:
        diff = difflib.unified_diff(source.splitlines(keepends=True), adapted.splitlines(keepends=True),
                                    fromfile=f"original/{name}.py", tofile=f"local/{name}.py")
        (OUT / (name + ".diff")).write_text("".join(diff), encoding="utf-8", newline="\n")
    module = types.ModuleType(name)
    module.__file__ = str(path)
    if bindings:
        module.__dict__.update(bindings)
    module.__dict__["LOCAL_IMPLEMENTATION_SHA256"] = implementation["executed_sha256"]
    print(json.dumps(implementation), flush=True)
    (OUT / (name + ".implementation.json")).write_text(json.dumps(implementation, indent=2), encoding="utf-8")
    exec(compile(adapted, str(path), "exec"), module.__dict__)
    return module


def replay():
    module = load_adapted("replay_new_models", {})
    original = module.load_model

    def cuda_load(path):
        model = original(path)
        return model.to(DEVICE) if isinstance(model, torch.nn.Module) else model

    module.load_model = cuda_load
    module.predict = predict
    try:
        module.main()
    finally:
        source = ROOT / "audit/reruns/new_model_replay.json"
        if source.is_file():
            (OUT / source.name).write_bytes(source.read_bytes())


def sparse_lightgcn(adjacency, embedding, layers):
    csr = torch.sparse_csr_tensor(torch.from_numpy(adjacency.indptr).to(DEVICE),
                                  torch.from_numpy(adjacency.indices).to(DEVICE),
                                  torch.from_numpy(adjacency.data).to(DEVICE),
                                  size=adjacency.shape, device=DEVICE)
    current = torch.from_numpy(embedding).to(DEVICE)
    total = current.clone()
    for _ in range(layers):
        current = torch.sparse.mm(csr, current)
        total += current
    return (total / (layers + 1)).cpu().numpy()


def matmul(left, right):
    return (torch.from_numpy(left).to(DEVICE) @ torch.from_numpy(right).to(DEVICE)).cpu().numpy()


def verify():
    module = load_adapted("verify_new_run", {
        "    accumulated, propagated = embedding0.copy(), embedding0.copy()\n"
        "    for _ in range(checkpoint[\"layers\"]):\n"
        "        propagated = adjacency @ propagated\n"
        "        accumulated += propagated\n"
        "    expected_embedding = accumulated / (checkpoint[\"layers\"] + 1)":
            '    expected_embedding = sparse_lightgcn(adjacency, embedding0, checkpoint["layers"])',
        "le_users[user_ids] @ le_games.T": "matmul(le_users[user_ids], le_games.T)",
        "svd_users[user_ids] @ svd_items": "matmul(svd_users[user_ids], svd_items)",
        "values = model.predict(x).astype(np.float32)": "values = hgb_predict(model, x)",
        "model.load_state_dict(checkpoint[\"state_dict\"]); model.eval()":
            'model.load_state_dict(checkpoint["state_dict"]); model.to("cuda:0").eval()',
        "model(torch.from_numpy(x[start:start + 4096])).numpy()":
            'model(torch.from_numpy(x[start:start + 4096]).to("cuda:0")).cpu().numpy()',
    }, {"hgb_predict": hgb_predict, "sparse_lightgcn": sparse_lightgcn, "matmul": matmul})
    failures = []
    for phase in ("protocol", "backbone", "controls", "markets", "replay"):
        sys.argv = [module.__file__, "--root", str(ROOT), "--phase", phase,
                    "--out", str(OUT / f"v1_{phase}.json")]
        try:
            module.main()
        except Exception as error:
            failures.append((phase, str(error)))
            print(f"V1 {phase} failed: {error}", file=sys.stderr, flush=True)
    if failures:
        raise RuntimeError(f"V1 verification failures: {failures}")


def guard_replay():
    module = load_adapted("constant_feature_guard", {
        "write_json(ROOT/'audit/constant_guard_replay.json',result)":
            "write_json(LOCAL_OUTPUT,result)",
    }, {"LOCAL_OUTPUT": OUT / "constant_guard_replay.json"})
    original = module.load_model
    module.load_model = lambda path: original(path).to(DEVICE)
    module.replay_guard()


def guard_verify():
    module = load_adapted("verify_constant_guard", {
        "rowfile.file == str(path.relative_to(root))": "rowfile.file == path.relative_to(root).as_posix()",
        "return model, checkpoint": 'return model.to("cuda:0"), checkpoint',
        "return model.predict(x).astype(np.float32)": "return hgb_predict(model, x)",
        "tensor = torch.from_numpy(np.ascontiguousarray(x[start:start + 2048]))":
            'tensor = torch.from_numpy(np.ascontiguousarray(x[start:start + 2048])).to("cuda:0")',
        "(model.forward_members(tensor) if members else model(tensor)).numpy()":
            "(model.forward_members(tensor) if members else model(tensor)).cpu().numpy()",
        '"implementation_sha256": digest(Path(__file__))':
            '"implementation_sha256": LOCAL_IMPLEMENTATION_SHA256',
    }, {"hgb_predict": hgb_predict})
    sys.argv = [module.__file__, "--root", str(ROOT), "--out", str(OUT / "guard_verification.json")]
    module.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phases = {"replay": replay, "verify": verify, "guard-replay": guard_replay, "guard-verify": guard_verify}
    parser.add_argument("phase", choices=phases)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    ROOT, OUT = args.root.resolve(), args.out.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    DEVICE = setup_cuda(torch)
    phases[args.phase]()
