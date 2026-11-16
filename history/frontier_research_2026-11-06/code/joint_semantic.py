"""Frozen text-feature extension of the GPU game-partner joint scorer.

Exactly two new fits. Reuses benchmark fitting/evaluation and existing caches.
This module does not download/encode text and never falls back to CPU inference.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import benchmark as bench
from analyze_results import summarize_run

STUDY = bench.STUDY


def load_inputs(protocol):
    parent = bench.read_json(STUDY/"protocol.json")
    assert parent["training_seeds"] == [17] and parent["master_seed"] == protocol["seed"] == 17
    assert parent["epochs"] == protocol["epochs"] == 16
    assert parent["lr"] == protocol["learning_rate"] == .001
    assert parent["batch_size"] == protocol["batch_size"] == 512
    assert (protocol["width"],protocol["depth"],protocol["branches"],protocol["dropout"]) == (48,2,8,.05)
    assert protocol["risk_lambdas"] == [0.0]
    assert protocol["variants"] == ["semantic32","random32"] and protocol["output_dimension"] == 32
    dataset = bench.Dataset()
    world = bench.World(dataset,bench.read_json(bench.BASE/"configs/cpu_rebuild.json"))
    assert np.array_equal(dataset.games.game_index.to_numpy(),np.arange(dataset.n_games))
    manifest_path = STUDY/protocol["embedding_manifest"]
    if not manifest_path.exists():
        raise FileNotFoundError("Run the frozen MiniLM CUDA encoding first: missing " + str(manifest_path))
    manifest = bench.read_json(manifest_path)
    embedding_path = Path(manifest["embedding_file"])
    assert manifest["method"] == "minilm" and manifest["seed"] == 17
    assert manifest["device"].startswith("cuda") and manifest["dimensions"] == 384
    assert manifest["embedding_row_order"] == "row i corresponds to game_index i"
    assert all(manifest["model"][key] == protocol["encoder"][key] for key in ("repo","revision"))
    assert bench.sha(embedding_path) == manifest["embedding_sha256"]
    assert manifest["source_hashes"]["games.csv.gz"] == bench.sha(bench.BASE/"data/games.csv.gz")
    embedding = np.load(embedding_path,allow_pickle=False)
    assert embedding.shape == (dataset.n_games,384) and embedding.dtype == np.float32
    assert np.isfinite(embedding).all()
    source_hashes = {str(manifest_path):bench.sha(manifest_path),str(embedding_path):bench.sha(embedding_path)}
    training_path = STUDY/protocol["training_cache"]
    with np.load(training_path) as saved:
        c = {key:saved[key].copy() for key in bench.FIELDS}
        y, weight = saved["label"].copy(),saved["weight"].copy()
    assert len(y)==len(weight)==len(c["a"]) and np.isfinite(y).all() and np.isfinite(weight).all()
    assert (weight>0).all() and (c["a"]>0).all()
    assert np.all(dataset.pair_split[c["pair"][c["pair"]>=0]]=="train")
    source_hashes[str(training_path)] = bench.sha(training_path)
    provenance = bench.read_json(STUDY/"results/data_provenance.json")
    markets = {}
    for split,count in (("validation",24),("A",80),("B",80)):
        markets[split] = []
        for index in range(count):
            path = STUDY/"cache"/f"{split}_{index:03}.npz"
            digest = bench.sha(path)
            assert digest == provenance["candidates"][path.name]
            source_hashes[str(path)] = digest
            with np.load(path) as saved:
                candidate = {key:saved[key].copy() for key in bench.FIELDS}
                roster = saved["roster"].copy()
            markets[split].append((candidate,roster))
    baseline_records = [json.loads(line) for line in (STUDY/"results/runs.jsonl").read_text().splitlines() if line.strip()]
    baseline_records = [row for row in baseline_records if row["run"]==protocol["baseline_run"]]
    assert len(baseline_records)==1 and baseline_records[0]["status"]=="PASS"
    baseline = baseline_records[0]
    baseline_dir = STUDY/"results/runs"/baseline["run"]
    assert bench.sha(baseline_dir/"market_metrics.csv")==baseline["metrics_sha256"]
    return dataset,world,embedding,c,y,weight,markets,baseline,source_hashes


@torch.inference_mode()
def feature_extensions(embedding,protocol,out):
    raw = torch.as_tensor(embedding,device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(protocol["seed"])
    projection = torch.randn((384,32),device="cuda",generator=generator,dtype=torch.float32)/math.sqrt(32)
    semantic = F.normalize(raw@projection,p=2,dim=1,eps=1e-12)
    generator = torch.Generator(device="cuda").manual_seed(protocol["seed"])
    random = F.normalize(torch.randn((len(raw),32),device="cuda",generator=generator,dtype=torch.float32),p=2,dim=1,eps=1e-12)
    torch.cuda.synchronize()
    values = {"semantic32":semantic.cpu().numpy(),"random32":random.cpu().numpy()}
    np.savez_compressed(out/"frozen_game_extensions.npz",projection=projection.cpu().numpy(),**values)
    assert all(np.isfinite(value).all() for value in values.values())
    return values


def annotated_metrics(path,markets):
    frame = pd.read_csv(path/"market_metrics.csv",keep_default_na=False)
    frame = frame[frame.risk==0].copy().reset_index(drop=True)
    diagnostics = []
    with np.load(path/"predictions.npz") as predictions:
        for row in frame.itertuples(index=False):
            c,roster = markets[row.regime][int(row.market)]
            ids = predictions[f"{row.regime}_{int(row.market):03}_selected_risk0.0"]
            validation = bench.validate_allocation(c,ids,int(row.budget))
            assert validation["actions"]==row.actions and validation["exposures"]==row.exposures
            action = c["a"][ids]
            joint,personal = int((action>=2).sum()),int((action==1).sum())
            diagnostics.append(dict(joint_selected_actions=joint,personal_selected_actions=personal,
                invitation_selected_actions=int(np.isin(action,[2,3]).sum()),
                dual_exposure_selected_actions=int(np.isin(action,[4,5]).sum()),
                joint_assigned_users=2*joint,assigned_users=2*joint+personal,
                unassigned_users=len(roster)-2*joint-personal))
    return pd.concat([frame,pd.DataFrame(diagnostics)],axis=1)


def aggregate(out,records,markets,protocol):
    frames,rows = {},[]
    for variant,record,path in records:
        frame = annotated_metrics(path,markets)
        frames[variant] = frame
        rows.extend(dict(variant=variant,**row) for row in summarize_run(record,frame))
    pd.DataFrame(rows).to_csv(out/"summary.csv",index=False)
    contrasts = []
    for treatment,control in (("semantic32","random32"),("semantic32","base"),("random32","base")):
        for regime in ("B","A"):
            left=frames[treatment].query("regime==@regime").sort_values("market")
            right=frames[control].query("regime==@regime").sort_values("market")
            assert np.array_equal(left.market,right.market) and np.array_equal(left.users,right.users)
            users=left.users.to_numpy(dtype=float)
            delta=left.expected_sum.to_numpy()-right.expected_sum.to_numpy()
            indices=np.random.default_rng(17).integers(0,len(users),size=(2000,len(users)))
            draws=delta[indices].sum(1)/users[indices].sum(1)
            contrasts.append(dict(treatment=treatment,control=control,regime=regime,
                delta_net_per_user=float(delta.sum()/users.sum()),
                delta_joint_assignment_fraction=float((left.joint_assigned_users.sum()-right.joint_assigned_users.sum())/users.sum()),
                descriptive_paired_market_interval95=np.quantile(draws,[.025,.975]).tolist()))
    bench.dump(out/"comparisons.json",dict(seed=17,bootstrap=protocol["bootstrap"],comparisons=contrasts,
        limitation="Fixed-world proxy joint activity outcomes; market resampling is not a population or cross-seed confidence interval."))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-inputs",action="store_true",help="CPU input integrity checks only; no projection, fitting or inference")
    args=parser.parse_args()
    protocol_path=STUDY/"joint_semantic_protocol.json"
    protocol=bench.read_json(protocol_path)
    dataset,world,embedding,c,y,weight,markets,baseline,source_hashes=load_inputs(protocol)
    if args.check_inputs:
        print(json.dumps(dict(inputs="PASS",games=dataset.n_games,embedding_shape=list(embedding.shape),training_rows=len(y),new_gpu_fits=0)))
        return
    out=STUDY/"results/joint_semantic"
    out.mkdir(parents=True,exist_ok=True)
    ledger=out/"runs.jsonl"
    assert not ledger.exists(),"Preserve previous attempts; do not silently overwrite/retry this frozen module"
    bench.dump(out/"protocol_frozen.json",protocol)
    bench.dump(out/"input_provenance.json",dict(protocol_sha256=bench.sha(protocol_path),code_sha256=bench.sha(Path(__file__)),
        benchmark_code_sha256=bench.sha(Path(bench.__file__)),sources=source_hashes,
        baseline_checkpoint_sha256=baseline["checkpoint_sha256"],baseline_metrics_sha256=baseline["metrics_sha256"]))
    bench.setup_cuda(torch)
    bench.seed_everything(17,4)
    bench.dump(out/"environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        deterministic=torch.are_deterministic_algorithms_enabled(),precision=torch.backends.cuda.matmul.fp32_precision))
    extensions=feature_extensions(embedding,protocol,out)
    validation=bench.concatenate([candidate for candidate,_ in markets["validation"]])
    validation=bench.take(validation,validation["a"]>0)
    yv=world.truth(validation,"coordination")["expected"]
    records=[("base",baseline,STUDY/"results/runs"/baseline["run"])]
    for variant in protocol["variants"]:
        extended=copy.copy(world)
        extended.games=np.column_stack([world.games,extensions[variant]]).astype(np.float32)
        layout=bench.FeatureLayout(world.users.shape[1],extended.games.shape[1],6,9,
            action_swap=[0,1,3,2,4,5],context_swap=[1,0,3,2,4,5,6,7,8])
        x=bench.feature(c,world.users,extended.games)
        xv=bench.feature(validation,world.users,extended.games)
        run=f"coordination__tabm8__mixed__{variant}__s17"
        destination=out/"runs"/run
        destination.mkdir(parents=True)
        record=dict(run=run,family="coordination",model="tabm8",condition="mixed",graph=variant,seed=17,
                    base_game_dimension=world.games.shape[1],game_dimension=extended.games.shape[1],extra_dimension=32)
        started=time.perf_counter()
        try:
            model,info=bench.fit("tabm8",layout,x,y,weight,xv,yv,17,protocol["epochs"])
            torch.save(dict(state_dict={key:value.cpu() for key,value in model.state_dict().items()},model="tabm8",variant=variant,
                layout=layout.to_dict(),mean=x.mean(0),scale=np.maximum(x.std(0),.01),mask=info["mask"],seed=17,
                selected_epoch=info["selected_epoch"]),destination/"model.pt")
            bench.dump(destination/"training.json",info)
            bench.evaluate(model,world.users,extended,"coordination",markets,destination,run,info,[0.0])
            record.update(status="PASS",**{key:value for key,value in info.items() if key!="history"},
                checkpoint_sha256=bench.sha(destination/"model.pt"),metrics_sha256=bench.sha(destination/"market_metrics.csv"))
            del model
        except Exception:
            record.update(status="FAIL",error=traceback.format_exc())
        record["elapsed_seconds"]=time.perf_counter()-started
        with ledger.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(record,allow_nan=False)+"\n")
        print(json.dumps(record,ensure_ascii=False),flush=True)
        if record["status"]!="PASS":
            raise RuntimeError("Frozen joint semantic module failed; retain diagnostics before any revised protocol")
        records.append((variant,record,destination))
    assert records[1][1]["parameters"]==records[2][1]["parameters"]
    aggregate(out,records,markets,protocol)
    bench.dump(out/"completion.json",dict(status="PASS",new_fits=2,reused_baseline_fits=1,seed=17,
        protocol_sha256=bench.sha(protocol_path),baseline_parameters=baseline["parameters"],
        extended_parameters=records[1][1]["parameters"],trainable_parameter_delta=records[1][1]["parameters"]-baseline["parameters"],
        feature_cache_sha256=bench.sha(out/"frozen_game_extensions.npz")))


if __name__=="__main__":
    main()
