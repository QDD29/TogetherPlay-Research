"""Predeclared CUDA screening of joint recommendation hypotheses.

All outcomes are from the packaged local proxy simulation, not real feedback.
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import copy
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORKSPACE = STUDY.parent
BASE = WORKSPACE / ".togetherplay_work/baseline"
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(WORKSPACE / "local_reproduction_results"))
from togetherplay.common import read_json, seed_everything
from togetherplay.data import Dataset
from togetherplay.models import FeatureLayout, build_model
from togetherplay.simulator import World, market_candidates
from togetherplay.allocation import greedy, validate_allocation
from gpu_runtime import setup_cuda
from challengers import build_challenger

FIELDS = ("u", "v", "g", "a", "pair", "context")


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class GuardedModel(nn.Module):
    def __init__(self, core, mask):
        super().__init__()
        self.core = core
        self.register_buffer("mask", torch.as_tensor(mask, dtype=torch.long))

    def forward_members(self, x):
        # A train-only projection at the raw input is equivalent to setting the
        # standardized constant directions to zero, for each raw role.
        x = x.clone()
        x[:, self.mask] = self.core.input_mean[self.mask]
        return self.core.forward_members(x)

    def forward(self, x):
        return self.forward_members(x).mean(1)

    def loss(self, x, y, weight):
        values = (self.forward_members(x) - y[:, None]).square()
        return (values * weight[:, None]).sum() / (weight.sum() * values.shape[1])


def feature(c, users, games):
    return np.column_stack([users[c["u"]], users[c["v"]], games[c["g"]],
                            np.eye(6, dtype=np.float32)[c["a"]], c["context"]]).astype(np.float32)


def train_mask(x, layout, mean):
    swap = layout.swap(x)
    low = np.minimum(x.min(0), swap.min(0))
    high = np.maximum(x.max(0), swap.max(0))
    mask = np.flatnonzero((low == high) & (low == mean))
    permutation, _ = layout.permutation()
    marked = np.zeros(x.shape[1], dtype=bool)
    marked[mask] = True
    assert np.array_equal(marked, marked[permutation])
    return mask


@torch.inference_mode()
def predict(model, x, batch=4096):
    model.eval()
    outputs = []
    for start in range(0, len(x), batch):
        tensor = torch.as_tensor(x[start:start+batch], device="cuda")
        outputs.append(model.forward_members(tensor).cpu().numpy())
    return np.concatenate(outputs)


def build(name, layout, mean, scale, mask):
    if name in ("tabm8", "symmetric_mlp"):
        core = build_model("tabm" if name == "tabm8" else name, layout, width=48,
                           depth=2, branches=8 if name == "tabm8" else 1,
                           dropout=.05, mean=mean, scale=scale)
        return GuardedModel(core, mask)
    return build_challenger(name, layout, mean, scale, mask)


def fit(name, layout, x, y, weight, xv, yv, seed, epochs):
    seed_everything(seed, 4)
    mean, scale = x.mean(0), np.maximum(x.std(0), .01)
    mask = train_mask(x, layout, mean)
    model = build(name, layout, mean, scale, mask).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
    xt, yt, wt = [torch.from_numpy(a).to("cuda") for a in (x, y, weight)]
    rng = np.random.default_rng(seed)
    history, best_rmse, best_state, best_epoch = [], float("inf"), None, 0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(x), 512):
            ids = torch.as_tensor(order[start:start+512], device="cuda")
            opt.zero_grad(set_to_none=True)
            loss = model.loss(xt[ids], yt[ids], wt[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            losses.append(float(loss.detach()))
        predictions = predict(model, xv).mean(1)
        rmse = float(np.sqrt(np.mean((predictions-yv)**2)))
        history.append(dict(epoch=epoch, train_mse=float(np.mean(losses)), validation_rmse=rmse))
        if rmse < best_rmse:
            best_rmse, best_epoch = rmse, epoch
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    torch.cuda.synchronize()
    seconds = time.perf_counter()-started
    sample = torch.from_numpy(xv[:128]).to("cuda")
    with torch.inference_mode():
        swap_error = float((model(sample)-model(layout.swap(sample))).abs().max())
    assert swap_error <= 1e-6
    info = dict(history=history, selected_epoch=best_epoch, validation_rmse=best_rmse,
                fit_seconds=seconds, parameters=sum(p.numel() for p in model.parameters()),
                mask=mask.tolist(), swap_error=swap_error,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    return model, info


def concatenate(candidates):
    return {key:np.concatenate([c[key] for c in candidates]) for key in FIELDS}


def take(candidates, indices):
    return {key:candidates[key][indices] for key in FIELDS}


def data_profile(c, weights, games):
    action = c["a"]
    multi = games[c["g"], 32] > .5
    return dict(rows=len(action), actions={str(i):int((action==i).sum()) for i in range(6)},
                nonmultiplayer_personal=int(((action==1)&~multi).sum()),
                effective_weighted_sample_size=float(weights.sum()**2 / np.square(weights).sum()))


def prepare(protocol, dataset, world):
    cache = STUDY / "cache"
    cache.mkdir(exist_ok=True)
    markets = {}
    market_rng = np.random.default_rng(protocol["master_seed"])
    market_seeds = {}
    for split, count in (
        ("train", 48), ("validation", 24),
        ("A", protocol["markets_per_regime"]), ("B", protocol["markets_per_regime"])
    ):
        pair_split = {"A":"train", "B":"test"}.get(split, split)
        markets[split] = []
        market_seeds[split] = []
        for index in range(count):
            # One fixed master seed generates reproducible market samples;
            # these are observations, not independent experimental seeds.
            market_seed = int(market_rng.integers(0, 2**31 - 1))
            market_seeds[split].append(market_seed)
            c, roster = market_candidates(dataset, world, pair_split, market_seed, world.config["market"])
            assert np.all(dataset.pair_split[c["pair"][c["pair"]>=0]] == pair_split)
            path = cache / f"{split}_{index:03}.npz"
            np.savez_compressed(path, **c, roster=roster)
            markets[split].append((c, roster))
    dump(STUDY / "results/data_provenance.json", dict(
        baseline=str(BASE), world_seed=17, master_seed=protocol["master_seed"],
        market_substream_seeds=market_seeds, pair_splits_disjoint=True,
        candidates={p.name:sha(p) for p in sorted(cache.glob("*.npz"))},
        baseline_inputs={p:sha(BASE/p) for p in (
            "src/togetherplay/simulator.py","data/observable_features.npz",
            "checkpoints/backbone/embeddings.npz","data/dense_capped2000/friendships.csv.gz")},
    ))
    return markets


def social_tables(dataset, users, shuffled=False):
    edges = dataset.pairs[dataset.pair_split=="train"]
    if shuffled:
        permutation = np.random.default_rng(17).permutation(len(users))
        edges = permutation[edges]
    source = np.r_[edges[:,0], edges[:,1]]
    target = np.r_[edges[:,1], edges[:,0]]
    embedding = torch.from_numpy(users[:,:32]).to("cuda")
    # Sparse matmul avoids nondeterministic CUDA scatter accumulation.
    from scipy import sparse
    adjacency = sparse.csr_matrix((np.ones(len(source),np.float32),(source,target)),
                                   shape=(len(users),len(users)))
    degree = np.asarray(adjacency.sum(1)).ravel()
    adjacency.data /= np.repeat(np.maximum(degree,1), np.diff(adjacency.indptr))
    tensor = torch.sparse_csr_tensor(torch.from_numpy(adjacency.indptr).to("cuda"),
                                     torch.from_numpy(adjacency.indices).to("cuda"),
                                     torch.from_numpy(adjacency.data).to("cuda"),
                                     size=adjacency.shape, device="cuda")
    neighbors = torch.sparse.mm(tensor, embedding).cpu().numpy()
    return np.column_stack([users, neighbors]).astype(np.float32)


def evaluate(model, user_table, world, family, markets, output, run_id, info, risk_lambdas):
    rows, predictions = [], {}
    for regime in ("A", "B"):
        for index, (c, roster) in enumerate(markets[regime]):
            truth = world.truth(c, family)["expected"]
            members = predict(model, feature(c, user_table, world.games))
            mean, std = members.mean(1), members.std(1)
            mean[c["a"]==0] = 0.
            std[c["a"]==0] = 0.
            predictions[f"{regime}_{index:03}_mean"] = mean
            predictions[f"{regime}_{index:03}_std"] = std
            active = c["a"] > 0
            personal_nonmp = (c["a"]==1)&(world.games[c["g"],32]<.5)
            budget = int(.75*len(roster))
            oracle_ids = greedy(c, truth, budget, 1., 0.)
            oracle_value = float(truth[oracle_ids].sum(dtype=np.float64))
            for risk in risk_lambdas:
                ids = greedy(c, mean-risk*std, budget, 1., 0.)
                constraints = validate_allocation(c, ids, budget)
                err = mean[active].astype(float)-truth[active]
                expected_sum = float(truth[ids].sum(dtype=np.float64))
                rows.append(dict(run=run_id, family=family, regime=regime, market=index, risk=risk,
                                 users=len(roster), candidates=len(mean), actions=constraints["actions"],
                                 exposures=constraints["exposures"], budget=budget, conflicts=0,
                                 expected_sum=expected_sum, net_per_user=expected_sum/len(roster),
                                 oracle_greedy_sum=oracle_value, oracle_greedy_gap=(oracle_value-expected_sum)/len(roster),
                                 active_rows=int(active.sum()), absolute_error_sum=float(np.abs(err).sum()),
                                 squared_error_sum=float(np.square(err).sum()),
                                 nonmp_rows=int(personal_nonmp.sum()),
                                 nonmp_squared_error_sum=float(np.square(mean[personal_nonmp]-truth[personal_nonmp]).sum(dtype=float)),
                                 negative_selected_actions=int((truth[ids]<0).sum()),
                                 parameters=info["parameters"]))
                predictions[f"{regime}_{index:03}_selected_risk{risk}"] = ids
    import pandas as pd
    pd.DataFrame(rows).to_csv(output/"market_metrics.csv", index=False)
    np.savez_compressed(output/"predictions.npz", **predictions)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = read_json(STUDY/"protocol.json")
    if not args.smoke and (STUDY/"results/runs.jsonl").exists():
        raise RuntimeError("Existing benchmark results are protected; use a new explicitly archived study before rerunning. No caches or results were changed.")
    device = setup_cuda(torch)
    seed_everything(17, 4)
    cfg = read_json(BASE/"configs/cpu_rebuild.json")
    dataset, world = Dataset(), None
    world = World(dataset, cfg)
    if args.smoke:
        layout = FeatureLayout(world.users.shape[1],world.games.shape[1],6,9,
                               action_swap=[0,1,3,2,4,5],context_swap=[1,0,3,2,4,5,6,7,8])
        rng = np.random.default_rng(17)
        x = rng.normal(size=(128,layout.input_dim)).astype(np.float32)
        for name in protocol["models"]:
            model, info = fit(name,layout,x,np.zeros(128,np.float32),np.ones(128,np.float32),
                              x,np.zeros(128,np.float32),17,1)
            print(name,info["parameters"],info["swap_error"],flush=True)
        return
    dump(STUDY/"results/environment.json",dict(
        python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        device=str(device), numpy=np.__version__, threads=torch.get_num_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        precision=torch.backends.cuda.matmul.fp32_precision,
        protocol_sha256=sha(STUDY/"protocol.json"),
        code_sha256={p.name:sha(p) for p in HERE.glob("*.py")}))
    markets = prepare(protocol,dataset,world)
    tables = {"base":world.users, "social":social_tables(dataset,world.users),
              "shuffled_social":social_tables(dataset,world.users,True)}
    for name, table in tables.items():
        np.save(STUDY/"cache"/f"users_{name}.npy", table)
    validation_c = concatenate([c for c,_ in markets["validation"]])
    validation_c = take(validation_c, validation_c["a"] > 0)
    augmented_c = concatenate([c for c,_ in markets["train"]])
    ledger = STUDY/"results/runs.jsonl"
    assert not ledger.exists(), "Use a new study directory for a new benchmark"
    for family_index, family in enumerate(protocol["families"]):
        tr = np.load(BASE/f"data/simulation/{family}/training.npz")
        original_ids = np.flatnonzero(tr["feedback_complete"])
        original_c = {k:tr[k][original_ids] for k in FIELDS}
        assert np.all(dataset.pair_split[original_c["pair"][original_c["pair"]>=0]] == "train")
        original_y, original_w = tr["label"][original_ids], tr["weight"][original_ids]
        # Only realized observed training feedback is exposed to model fitting.
        augmented = world.execute(augmented_c,family,protocol["master_seed"])
        available = np.flatnonzero(augmented["feedback_complete"] & (augmented_c["a"]>0))
        rng = np.random.default_rng(protocol["master_seed"])
        n_original = len(original_y)
        assert len(available) >= n_original-n_original//2
        left = rng.choice(n_original, n_original//2, replace=False)
        right = rng.choice(available, n_original-len(left), replace=False)
        mixed_c = concatenate([take(original_c,left),take(augmented_c,right)])
        mixed_y = np.r_[original_y[left],augmented["label"][right]]
        mixed_w = np.r_[original_w[left],augmented["weight"][right]]
        pools = {"original":(original_c,original_y,original_w),
                 "mixed":(mixed_c,mixed_y,mixed_w)}
        if family=="coordination":
            indices = rng.choice(n_original,n_original,replace=True)
            pools["resampled"]=(take(original_c,indices),original_y[indices],original_w[indices])
        dump(STUDY/"results"/f"training_profile_{family}.json",
             {name:data_profile(c,w,world.games) for name,(c,y,w) in pools.items()})
        np.savez_compressed(STUDY/"cache"/f"training_{family}_mixed.npz",**mixed_c,label=mixed_y,weight=mixed_w)
        yv = world.truth(validation_c,family)["expected"]
        tasks = [(name,condition,"base") for condition in ("original","mixed") for name in protocol["models"]]
        tasks += [("tabm8","mixed",graph) for graph in ("social","shuffled_social")]
        if family=="coordination":
            tasks += [("tabm8","resampled","base")]
        for name, condition, graph in tasks:
            user_table = tables[graph]
            layout = FeatureLayout(user_table.shape[1],world.games.shape[1],6,9,
                                   action_swap=[0,1,3,2,4,5],context_swap=[1,0,3,2,4,5,6,7,8])
            c,y,w = pools[condition]
            x = feature(c,user_table,world.games)
            xv = feature(validation_c,user_table,world.games)
            for seed in protocol["training_seeds"]:
                run_id=f"{family}__{name}__{condition}__{graph}__s{seed}"
                out=STUDY/"results/runs"/run_id
                out.mkdir(parents=True)
                record=dict(run=run_id,family=family,model=name,condition=condition,graph=graph,seed=seed)
                started=time.perf_counter()
                try:
                    model,info=fit(name,layout,x,y,w,xv,yv,seed,protocol["epochs"])
                    torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                                    model=name,layout=layout.to_dict(),condition=condition,graph=graph,
                                    mean=x.mean(0),scale=np.maximum(x.std(0),.01),mask=info["mask"],
                                    seed=seed,selected_epoch=info["selected_epoch"]),out/"model.pt")
                    dump(out/"training.json",info)
                    risks=protocol["risk_lambdas"] if name=="tabm8" else [0.]
                    evaluate(model,user_table,world,family,markets,out,run_id,info,risks)
                    record.update(status="PASS",**{k:v for k,v in info.items() if k!="history"},
                                  checkpoint_sha256=sha(out/"model.pt"),
                                  metrics_sha256=sha(out/"market_metrics.csv"))
                except Exception:
                    record.update(status="FAIL",error=traceback.format_exc())
                    print(record["error"],flush=True)
                record["elapsed_seconds"]=time.perf_counter()-started
                with ledger.open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps(record,allow_nan=False)+"\n")
                print(run_id,record["status"],round(record["elapsed_seconds"],2),flush=True)
                if record["status"]=="FAIL":
                    raise RuntimeError("Benchmark stopped on failure; preserve diagnosis before resuming")
                del model
    dump(STUDY/"results/completion.json",dict(status="PASS",planned_runs=protocol["planned_runs"],
         completed_runs=len(ledger.read_text().splitlines()),protocol_sha256=sha(STUDY/"protocol.json")))


if __name__=="__main__":
    main()
