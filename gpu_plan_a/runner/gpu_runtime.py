"""Shared settings for the deterministic FP32 GPU runs."""

import os

import numpy as np


def setup_cuda(torch):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_default_dtype(torch.float32)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    assert torch.cuda.is_available() and torch.cuda.get_device_capability(device) == (12, 0)
    assert "sm_120" in torch.cuda.get_arch_list()
    return device


def neural_predict(model, x, *, members=False, batch_size=2048):
    import torch

    device = next(model.parameters()).device
    assert device.type == "cuda"
    parts = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(x[start:start + batch_size], dtype=np.float32)).to(device)
            values = model.forward_members(batch) if members else model(batch)
            parts.append(values.cpu().numpy())
    return np.concatenate(parts)
