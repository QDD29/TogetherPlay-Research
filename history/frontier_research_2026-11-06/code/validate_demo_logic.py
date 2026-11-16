"""Repeatable CPU/Node logic audit for the offline joint-recommendation demo.

Reads frozen CUDA predictions only. Does not train or score a neural model.
Default: verify exported HTML and require it to match the current template.
--target template: test the current template using the last export's payload,
before the root agent performs the next export. No real browser is controlled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
BASE = STUDY.parent / ".togetherplay_work/baseline"
sys.path.insert(0, str(BASE / "src"))
from togetherplay.allocation import greedy

PREDICTION_PATHS = {
    "tabm": "results/runs/coordination__tabm8__mixed__base__s17/predictions.npz",
    "cross": "results/runs/coordination__pair_cross__mixed__base__s17/predictions.npz",
    "attention": "results/runs/coordination__token_attention__mixed__base__s17/predictions.npz",
    "social": "results/runs/coordination__tabm8__mixed__social__s17/predictions.npz",
    "semantic": "results/joint_semantic/runs/coordination__tabm8__mixed__semantic32__s17/predictions.npz",
}

HARNESS = r"""
const fs=require('fs'),vm=require('vm');const input=JSON.parse(fs.readFileSync(0,'utf8'));
const elements=new Map();
class Element{
 constructor(id){this.id=id;this.value=id==='risk'?'0':id==='budget'?'24':id==='browseMode'?'all':'';this.options=[];this.checked=false;this.textContent='';this._html=''}
 add(o){this.options.push(o);if(this.value==='')this.value=String(o.value)}
 set innerHTML(s){this._html=s;this.options=[];if(['market','model','focalSelect','browseGame','browsePartner'].includes(this.id))this.value=''}
 get innerHTML(){return this._html}
 querySelectorAll(){return[]}
}
const document={getElementById(id){if(!elements.has(id))elements.set(id,new Element(id));return elements.get(id)}};
const context={document,Option:function(text,value){return {text,value}},window:{},console};vm.createContext(context);
vm.runInContext(input.script,context);
const api=context.window.demoApi;let count=0;
for(const t of input.cases){
 const m=input.data.markets[t.market],r=api.allocate(m.candidates,t.model,t.risk,t.budget);
 if(JSON.stringify(r.chosen)!==JSON.stringify(t.ids))throw Error('Allocation mismatch '+JSON.stringify(t));
 const audit=api.allocationAudit(m.candidates,r,t.budget);
 if(audit.conflicts||audit.excess||audit.invalid)throw Error('Constraint failure');count++;
}
let filters=0;
for(const m of input.data.markets)for(const user of m.roster){
 const rows=api.focalRows(m,0,.25,user),joint=rows.filter(o=>o.c[3]>=2);if(!joint.length)continue;
 const first=joint[0].c,game=first[2],partner=first[0]===user?first[1]:first[0];
 for(const mode of ['partner','game'])for(const all of [false,true]){
  const filtered=api.filterRows(rows,user,mode,game,partner,all);
  for(const o of filtered){const c=o.c;
   if(c[3]<2||!(c[0]===user||c[1]===user))throw Error('Invalid focal filter');
   if(mode==='partner'&&c[2]!==game)throw Error('Game lock failed');
   if(mode==='game'&&(c[0]===user?c[1]:c[0])!==partner)throw Error('Partner lock failed');
   if(c!==m.candidates[o.i])throw Error('Uncached extrapolation');
  }filters++;
 }
}
if(api.publicGenres("['Action', 'Adventure']")!=='Action · Adventure'||api.publicGenres(['Strategy'])!=='Strategy'||api.publicGenres('nan')!=='未提供'||api.publicGenres('[]')!=='未提供')throw Error('Genre normalization failed');
for(const mode of ['partner','game','all']){
 const before=JSON.stringify(context.window.demoState.r.chosen);document.getElementById('browseMode').value=mode;document.getElementById('browseMode').onchange();
 if(before!==JSON.stringify(context.window.demoState.r.chosen))throw Error('Browsing changed global allocation');
}
const scenario=document.getElementById('market');
for(let i=0;i<input.data.markets.length;i++){
 scenario.value=String(i);scenario.onchange();const focal=document.getElementById('focalSelect');focal.value=String(input.data.markets[i].roster.at(-1));focal.onchange();
}
const model=document.getElementById('model');
for(let i=0;i<input.data.models.length;i++){
 model.value=String(i);model.oninput();if(context.window.demoState.mi!==i)throw Error('Model switching failed');
 if(input.data.models[i].key==='semantic'&&!document.getElementById('modelNote').textContent.includes('λ=0'))throw Error('Missing semantic scope note');
}
console.log(JSON.stringify({status:'PASS',allocation_cases:count,filter_cases:filters,dom_boot_and_navigation:true,all_model_switches:true,genre_normalization:true,no_gpu:true,real_browser_layout_verified:false}));
"""


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def script_from_html(html):
    match = re.search(r"<script>\s*(.*?)</script>", html, flags=re.S)
    if not match:
        raise ValueError("Expected one inline demo script")
    return match.group(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["template", "export"], default="export")
    parser.add_argument("--html", type=Path, default=STUDY / "demo/一起玩什么_联合推荐沙盘.html")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Node.js is required for JavaScript replay verification")
    started = time.perf_counter()
    html = args.html.read_text(encoding="utf-8")
    exported_script = script_from_html(html)
    marker = "const D="
    raw_payload = exported_script.split(marker, 1)[1]
    data, end = json.JSONDecoder().raw_decode(raw_payload)
    payload_text = raw_payload[:end]
    template_path = STUDY / "code/demo_template.html"
    template = template_path.read_text(encoding="utf-8")
    export_matches_template = html == template.replace("__DEMO_DATA__", payload_text)
    if args.target == "export" and not export_matches_template:
        raise AssertionError("Export is stale relative to the template. Export again, or use --target template before export")
    script = exported_script if args.target == "export" else script_from_html(template).replace("__DEMO_DATA__", payload_text)
    assert data["seed"] == 17 and data["family"] == "coordination" and data["regime"] == "B"
    assert [m["id"] for m in data["markets"]] == list(range(6))
    model_keys = [m["key"] for m in data["models"]]
    assert len(model_keys) == len(set(model_keys)) and set(model_keys) == set(PREDICTION_PATHS)
    cases, saved_checks, prediction_checks = [], 0, 0
    prediction_hashes = {key:digest(STUDY / PREDICTION_PATHS[key]) for key in model_keys}
    archives = {key:np.load(STUDY / PREDICTION_PATHS[key], allow_pickle=False) for key in model_keys}
    candidate_hashes = {}
    try:
        for market_position, market in enumerate(data["markets"]):
            index = market["id"]
            cache = STUDY / "cache" / f"B_{index:03}.npz"
            candidate_hashes[cache.name] = digest(cache)
            with np.load(cache, allow_pickle=False) as raw:
                c = {k:raw[k] for k in ["u", "v", "g", "a", "pair", "context"]}
                np.testing.assert_array_equal(market["roster"], raw["roster"])
            rows = market["candidates"]
            assert all(len(row) == 5 + len(model_keys) for row in rows)
            for offset, key in enumerate(["u", "v", "g", "a"]):
                np.testing.assert_array_equal([row[offset] for row in rows], c[key])
            for model_index, key in enumerate(model_keys):
                source = archives[key]
                mean, std = source[f"B_{index:03}_mean"], source[f"B_{index:03}_std"]
                assert mean.dtype == std.dtype == np.float32
                prediction = np.array([row[5+model_index] for row in rows], dtype=np.float64)
                np.testing.assert_array_equal(prediction[:, 0], mean.astype(np.float64))
                np.testing.assert_array_equal(prediction[:, 1], std.astype(np.float64))
                assert np.isfinite(prediction).all() and (prediction[:, 1] >= 0).all()
                prediction_checks += 1
                for tick in range(21):
                    risk = tick / 20
                    adjusted = mean-risk*std
                    assert adjusted.dtype == np.float32
                    for budget in [0, 1, int(.75*len(market["roster"])), len(market["roster"])]:
                        ids = greedy(c, adjusted, budget, 1., 0.).tolist()
                        cases.append(dict(market=market_position, model=model_index, risk=risk, budget=budget, ids=ids))
                    saved_key = f"B_{index:03}_selected_risk{risk}"
                    if saved_key in source.files:
                        np.testing.assert_array_equal(greedy(c, adjusted, int(.75*len(market["roster"])), 1., 0.), source[saved_key])
                        saved_checks += 1
    finally:
        for archive in archives.values():
            archive.close()
    result = subprocess.run([node, "-e", HARNESS],
                            input=json.dumps(dict(script=script, data=data, cases=cases), ensure_ascii=False),
                            text=True, capture_output=True, encoding="utf-8", check=True)
    report = json.loads(result.stdout)
    report.update(target=args.target, models=len(model_keys), model_keys=model_keys, markets=len(data["markets"]),
                  exact_source_prediction_checks=prediction_checks, saved_numpy_selection_checks=saved_checks,
                  export_matches_current_template=export_matches_template, html_sha256=digest(args.html),
                  template_sha256=digest(template_path), validator_sha256=digest(__file__),
                  prediction_sha256=prediction_hashes, candidate_sha256=candidate_hashes,
                  elapsed_seconds=time.perf_counter()-started, checked_utc=datetime.now(timezone.utc).isoformat(),
                  scope="CPU/Node logic audit of cached CUDA predictions, not a new model experiment or browser layout inspection",
                  semantic_risk_scope="Only risk0 has a frozen semantic experiment result; other lambdas are interactive replay logic checks",
                  command=[sys.executable, *sys.argv])
    path = args.report or STUDY / "results" / f"demo_{args.target}_logic_validation.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key:report[key] for key in ["status", "target", "models", "allocation_cases", "filter_cases", "exact_source_prediction_checks", "saved_numpy_selection_checks", "real_browser_layout_verified"]}, ensure_ascii=False))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
