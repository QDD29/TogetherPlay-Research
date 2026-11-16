"""Export a self-contained, read-only desktop explorer of completed frozen artifacts.

No teacher/student imports, inference, API calls, web assets, or live generation.
Run: python -m planb.export_demo [--root PROJECT_ROOT]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_payload(root):
    root = Path(root)
    paths = ["data/contexts.jsonl", "labels/actions.jsonl", "results/tabm8/predictions.jsonl", "results/summary.json"]
    missing = [p for p in paths if not (root / p).is_file()]
    if missing:
        raise FileNotFoundError("Complete frozen artifacts required before export: " + ", ".join(missing))
    contexts = {c["context_id"]: c for c in read_rows(root / paths[0])}
    labels = read_rows(root / paths[1])
    predictions = read_rows(root / paths[2])
    summary = read_json(root / paths[3])
    if summary.get("status") != "PASS":
        raise ValueError("Export requires completed PASS results")
    label_hash = sha256(root / paths[1])
    if summary.get("labels_sha256") != label_hash:
        raise ValueError("Summary and label fingerprint mismatch")
    row_map = {(r["context_id"], r["action"]): r for r in labels}
    if len(row_map) != len(labels):
        raise ValueError("Duplicate context/action label")
    output = {}
    seen = set()
    for prediction in predictions:
        key = (prediction["context_id"], prediction["action"])
        if key in seen:
            raise ValueError("Duplicate context/action prediction")
        seen.add(key)
        label = row_map[key]
        context = contexts[key[0]]
        if context["split"] not in ("test_A", "test_B") or prediction["split"] != context["split"]:
            raise ValueError("Demo predictions must use matching held-out test splits")
        if prediction["y"] != label["y"]:
            raise ValueError("Prediction truth differs from frozen teacher label")
        trace_path = root / "labels/traces" / (label["trace_key"] + ".json")
        trace = read_json(trace_path)
        if trace.get("status") != "valid" or trace["cache_key"] != label["trace_key"]:
            raise ValueError("Missing valid frozen teacher trace")
        if trace["context_id"] != key[0] or trace["action"] != key[1]:
            raise ValueError("Trace does not match selected context/action")
        if key[0] not in output:
            output[key[0]] = {k: context[k] for k in ("context_id", "split", "market_id", "u", "v", "game", "personas", "pre_memory", "rules")}
            output[key[0]]["actions"] = []
        kept = {k: label[k] for k in ("action", "y", "state", "experiences", "feedback_mask", "cost", "components", "trace_key")}
        kept.update(prediction=prediction["prediction"], decisions=trace["final_decisions"],
                    calls=trace["calls"], tokens=trace["tokens"], seconds=trace["seconds"],
                    rounds=[{"round": r["round"], "role": r["role"], "decision": r["decision"],
                             "repairs": max(0, len(r["attempts"]) - 1)} for r in trace["rounds"]])
        output[key[0]]["actions"].append(kept)
    expected = {(r["context_id"], r["action"]) for r in labels if r["split"] in ("test_A", "test_B")}
    if expected != seen:
        raise ValueError("Demo requires predictions for every frozen test action")
    for cid, value in output.items():
        if set(contexts[cid]["legal_actions"]) != {r["action"] for r in value["actions"]}:
            raise ValueError("Incomplete legal action group")
    optional = {}
    for name in ("generation", "cache_replay"):
        path = root / "audits" / f"{name}.json"
        if path.is_file():
            audit = read_json(path)
            optional[name] = {k: audit.get(k) for k in ("status", "contexts", "rows", "schema_repair_calls", "unavailable_accepts", "teacher_metrics", "frozen_generation_cost", "teacher_fingerprint", "labels_sha256")}
    return {"contexts": list(output.values()), "summary": summary, "audits": optional,
            "sources": [{"path": p, "sha256": sha256(root / p)} for p in paths],
            "counts": {"all_contexts": len(contexts), "all_actions": len(labels), "test_contexts": len(output), "test_actions": len(predictions)}}


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>TogetherPlay · 冻结行动实验室</title>
<style>
:root{--bg:#f4f6f8;--paper:#fff;--ink:#20252d;--muted:#727c8b;--line:#e3e7ec;--blue:#336bde;--soft:#edf3ff;--radius:17px}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,"Segoe UI","Microsoft YaHei",sans-serif;font-size:14px;line-height:1.55}button,select{font:inherit}button{cursor:pointer}button:focus-visible,select:focus-visible{outline:3px solid #91b5ff;outline-offset:3px}header{height:79px;background:var(--paper);border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;padding:0 4vw;gap:20px}.brand{font-size:19px;font-weight:740;letter-spacing:-.6px}.brand span{display:inline-grid;place-items:center;background:var(--ink);color:white;width:31px;height:31px;border-radius:10px;margin-right:10px;font-size:16px}.stamp,.label{font-size:11px;letter-spacing:1px;color:var(--muted)}.stamp i{display:inline-block;width:6px;height:6px;background:var(--blue);border-radius:50%;margin-right:8px}main{max-width:1370px;margin:auto;padding:35px 4vw 50px}.intro{display:flex;justify-content:space-between;align-items:flex-end;gap:30px;margin-bottom:26px}h1{font-size:32px;line-height:1.2;margin:5px 0 9px;letter-spacing:-1px}h2{font-size:18px;margin:0 0 4px}h3{font-size:14px;margin:0}.muted{color:var(--muted)}.intro p{margin:0}.tabbar{display:flex;gap:28px;border-bottom:1px solid var(--line);margin-bottom:24px}.tabbar button{border:0;background:none;padding:12px 0;color:var(--muted);border-bottom:2px solid transparent}.tabbar button.active{color:var(--ink);border-color:var(--blue);font-weight:650}.panel{background:var(--paper);border:1px solid var(--line);border-radius:var(--radius);padding:22px}.controls{display:flex;gap:18px;align-items:center;padding:17px 20px;margin-bottom:18px}.controls label{font-size:12px;color:var(--muted)}select{background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px 30px 8px 11px;max-width:100%;color:var(--ink)}.selector{flex:1}.selector select{width:100%;margin-top:5px}.pill{border:1px solid var(--line);background:#fff;border-radius:7px;padding:7px 12px;color:var(--muted);font-size:12px}.badge{color:var(--blue);background:var(--soft);font-size:11px;padding:5px 9px;border-radius:6px;white-space:nowrap}.layout{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(320px,1fr);gap:19px}.personas{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:18px}.personhead{display:flex;align-items:center;gap:11px;margin-bottom:19px}.avatar{background:#eef1f5;border:1px solid var(--line);font-size:17px;font-weight:650;width:39px;height:39px;display:grid;place-items:center;border-radius:12px}.personid{font-size:11px;color:var(--muted)}.row{display:flex;justify-content:space-between;gap:12px;margin-top:10px;font-size:12px}.row .muted{white-space:nowrap}.tinybar{height:4px;background:#edf0f4;border-radius:5px;overflow:hidden;margin-top:5px}.tinybar i{height:100%;display:block;background:#63718b;border-radius:5px}.memory{padding-top:13px;margin-top:16px;border-top:1px solid var(--line);font-size:11px;color:var(--muted);min-height:45px}.sectionhead{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px}.actions{display:flex;flex-wrap:wrap;gap:7px;margin-bottom:19px}.actions button{border:1px solid var(--line);color:var(--muted);background:white;border-radius:8px;padding:9px 12px;font-size:12px}.actions button.active{color:var(--blue);border-color:#b4caf6;background:var(--soft)}.response{border-top:1px solid var(--line);padding:15px 0 2px;display:grid;grid-template-columns:34px 1fr;gap:11px}.response+.response{margin-top:12px}.decision{font-size:12px;font-weight:650}.reason{font-size:12px;margin:5px 0;color:#5c6675}.terms{font-size:11px;color:var(--muted)}.empty{font-size:13px;color:var(--muted);padding:18px 0}.stategrid{display:grid;grid-template-columns:repeat(5,1fr);gap:5px;margin:18px 0 22px}.state{font-size:10px;color:var(--muted);text-align:center;border:1px solid var(--line);padding:10px 2px;border-radius:8px}.state b{font-size:14px;display:block;margin-bottom:3px}.state.selected{background:var(--soft);border-color:#b4caf6;color:var(--blue)}.scoregrid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.score{border:1px solid var(--line);border-radius:12px;padding:16px}.score strong{display:block;font-size:30px;font-weight:600;letter-spacing:-1px;line-height:1.3;margin:4px 0}.score.primary{background:#252c37;color:#fff;border-color:#252c37}.score.primary .muted{color:#b4bece}.score small{font-size:10px}.formula{margin:18px 0;padding:13px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);font-size:12px;color:var(--muted)}.breakdown{width:100%;border-collapse:collapse;margin-top:12px;font-size:12px}.breakdown th{color:var(--muted);font-weight:400}.breakdown th,.breakdown td{padding:9px 6px;text-align:right;border-bottom:1px solid var(--line)}.breakdown th:first-child,.breakdown td:first-child{text-align:left}.footnote{font-size:11px;color:var(--muted);margin-top:15px}.group{margin-top:19px}.scroll{overflow:auto}.modeltable{width:100%;border-collapse:collapse;font-size:13px}.modeltable th{text-align:left;font-weight:400;color:var(--muted);font-size:11px;background:#fafbfd}.modeltable td,.modeltable th{padding:15px 14px;border-bottom:1px solid var(--line);white-space:nowrap}.modeltable .chosen{background:var(--soft)}.modeltable tr:last-child td{border-bottom:0}.metricrow{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin:20px 0}.metric strong{display:block;font-size:26px;font-weight:600;margin:5px 0}.evidence{display:grid;grid-template-columns:1fr 1fr;gap:19px}.ruleitem{padding:16px 0;border-bottom:1px solid var(--line)}.ruleitem:last-child{border:0}.ruleitem p{font-size:12px;color:var(--muted);margin:5px 0 0}.code{font-family:Consolas,monospace;font-size:10px;word-break:break-all;color:var(--muted)}details{margin-top:17px}summary{cursor:pointer;font-size:12px;color:var(--muted)}pre{font-size:11px;white-space:pre-wrap;max-height:340px;overflow:auto;background:#f7f9fb;padding:15px;border-radius:8px}footer{margin-top:27px;display:flex;justify-content:space-between;gap:15px;font-size:11px;color:var(--muted)}[hidden]{display:none!important}@media(max-width:900px){.layout,.evidence{grid-template-columns:1fr}.intro{display:block}.intro .badge{display:inline-block;margin-top:15px}.controls{flex-wrap:wrap}.metricrow{grid-template-columns:1fr 1fr}header{padding:0 5vw}.stamp{display:none}}@media(max-width:550px){main{padding:25px 5vw}.personas{grid-template-columns:1fr}.intro h1{font-size:27px}.controls{display:block}.controls>div{margin-bottom:10px}.tabbar{gap:18px}.panel{padding:17px}.score strong{font-size:25px}}
</style></head><body>
<header><div class="brand"><span>t</span>TogetherPlay <small class="muted" style="font-size:11px;font-weight:400;margin-left:8px">RESEARCH / B</small></div><div class="stamp"><i></i>FROZEN EXPERIMENT · SEED 17</div></header>
<main><div class="intro"><div><div class="label">ONE CONTEXT. EVERY ACTION.</div><h1>一起玩什么，由行动揭晓。</h1><p class="muted">查看冻结情境中，玩家回应如何成为学生模型的学习目标。</p></div><span class="badge">离线证据浏览 · 不发起模型调用</span></div>
<nav class="tabbar" aria-label="演示页面"><button class="active" data-tab="lab" aria-selected="true">行动实验室</button><button data-tab="models" aria-selected="false">模型对照</button><button data-tab="evidence" aria-selected="false">证据与边界</button></nav>
<section id="lab"><div class="panel controls"><div><label for="split">测试分组</label><br><select id="split"><option value="test_A">A · 已见好友，新情境</option><option value="test_B">B · 留出好友反馈</option></select></div><div class="selector"><label for="context">冻结情境</label><select id="context"></select></div><div><span class="badge" id="game"></span></div></div>
<div class="layout"><div><div class="personas" id="personas"></div><div class="panel"><div class="sectionhead"><h2>一次推荐，分别回应</h2><span class="label">LLM PLAYER ACTIONS</span></div><div class="actions" id="actions"></div><div id="responses" aria-live="polite"></div><div class="footnote" id="callnote"></div></div></div><div class="panel"><div class="sectionhead"><h2>环境结算</h2><span class="badge">确定性规则</span></div><p class="muted" style="font-size:12px;margin:0">行为来自教师；资格、状态与收益由环境决定。</p><div class="stategrid" id="states"></div><div class="scoregrid"><div class="score primary"><span class="muted" style="font-size:11px">冻结教师净收益 Y</span><strong id="truth"></strong><small>当前动作的一次合成结果</small></div><div class="score"><span class="muted" style="font-size:11px">TabM-style · K=8 预测</span><strong id="prediction"></strong><small class="muted" id="error"></small></div></div><div class="formula">Y = Σ参与者 (体验 E − 0.35) − 动作成本</div><table class="breakdown"><thead><tr><th>参与反馈</th><th>玩家 u</th><th>玩家 v</th></tr></thead><tbody id="breakdown"></tbody></table><div class="row"><span class="muted">动作成本（已计入 Y）</span><b id="cost"></b></div><div class="footnote">未参与者无体验标签，也不扣除外部选项。<br>E = 0.5 G + 0.3 A + 0.2 C，权重为冻结的合成协议。</div></div></div>
<div class="panel group"><div class="sectionhead"><h2>同情境，全动作对照</h2><span class="muted" style="font-size:11px">点击行切换 · 同一初始快照</span></div><div class="scroll"><table class="modeltable"><thead><tr><th>动作</th><th>最终状态</th><th>冻结 Y</th><th>学生预测</th><th>绝对误差</th></tr></thead><tbody id="actiontable"></tbody></table></div></div></section>
<section id="models" hidden><div class="sectionhead"><div><h2>学生能否近似冻结教师？</h2><p class="muted" style="font-size:12px">直接读取已完成实验的分组指标；不在页面中训练或推理。</p></div><select id="metricSplit" aria-label="指标测试分组"><option value="test_A">A · 已见好友，新情境</option><option value="test_B">B · 留出好友反馈</option></select></div><div class="metricrow" id="metrics"></div><div class="panel"><div class="scroll"><table class="modeltable"><thead><tr><th>模型 / 消融</th><th>MAE ↓</th><th>RMSE ↓</th><th>Top-1 ↑</th><th>成对排序 ↑</th><th>MILP 净效用 / 人 ↑</th></tr></thead><tbody id="modelrows"></tbody></table></div><p class="footnote">Top-1 与排序按 context 分组；MILP 效用使用被选动作的冻结教师 Y 结算。结果仅适用于这个冻结合成世界。TabM-style 是仓库的 BatchEnsemble 改写实现，不是官方库复现。</p></div><div class="panel group"><h3>评价边界</h3><p class="muted" style="font-size:12px">单次合成标签不等于真实期望效用。K 个成员学习同一目标，其差异不代表不同玩家人格或真人行为概率。未执行的基线或增强实验不会填入成绩。</p><div id="modelnotes" class="footnote"></div></div></section>
<section id="evidence" hidden><div class="evidence"><div class="panel"><h2>可追溯的一次生成</h2><div id="audits"></div><details><summary>查看精简生成审计</summary><pre id="auditjson"></pre></details></div><div class="panel"><h2>可说什么，以及不能说什么</h2><div class="ruleitem"><h3>固定起点，独立动作</h3><p>每个动作从同一 Persona 与事前记忆快照出发，最多两轮；一个共享本地模型顺序扮演接触到推荐的玩家。</p></div><div class="ruleitem"><h3>缓存一次，反复使用</h3><p>此页面只浏览已导出的标签、轨迹与预测。切换动作不会调用 LLM；模型训练也无需重新生成标签。</p></div><div class="ruleitem"><h3>合成行为，不是人类测量</h3><p>Steam 支持拥有关系与好友事实；疲劳、信任、时间、角色与历史记忆等包含合成假设。理由文本是模型输出，不能证明心理机制。</p></div><div class="ruleitem"><h3>教师给行动，环境给结果</h3><p>教师只输出离散回应与偏好达成反馈。资格、参与人数、时间匹配、五状态、体验协议和成本由环境结算。</p></div></div></div><div class="panel group"><h2>源文件指纹</h2><p class="muted" style="font-size:12px">导出时核对标签、预测与轨迹的对应关系。以下 SHA-256 固定本页面采用的文件版本。</p><div id="sources"></div></div></section>
<footer><span>TogetherPlay · Plan B / 轻量本地研究原型</span><span>单次合成标签 ≠ 真实玩家满意度</span></footer></main>
<script type="application/json" id="frozen-data">__PAYLOAD__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('frozen-data').textContent);
const $=id=>document.getElementById(id), esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=(v,n=3)=>typeof v==='number'&&Number.isFinite(v)?v.toFixed(n):'—', pct=v=>typeof v==='number'?(100*v).toFixed(1)+'%':'—';
const actionNames={none:'不推荐',personal:'个人推荐 u',invite_u:'u 邀请 v',invite_v:'v 邀请 u',independent:'双方独立推荐',linked:'关联推荐'};
const stateNames=['无人参与','仅 u 参与','仅 v 参与','分别游玩','共同游玩'];
const decisions={accept:'接受',reject:'拒绝',counteroffer:'提出调整'};
const roles={lead:'主导',support:'辅助',flexible:'灵活'}, styles={cautious:'谨慎',adventurous:'探索',social:'社交',balanced:'均衡'};
let selectedAction='linked';
function current(){return D.contexts.find(c=>c.context_id===$('context').value)}
function slot(c,s){return c.rules.slot_labels?.[c.rules.slots.indexOf(s)]??('时段 '+s)}
function fillContexts(){const items=D.contexts.filter(c=>c.split===$('split').value);$('context').innerHTML=items.map((c,i)=>`<option value="${esc(c.context_id)}">${String(i+1).padStart(2,'0')} · ${esc(c.game.name)} · u${c.u} / v${c.v}</option>`).join('');renderLab()}
function persona(c,r){const p=c.personas[r],m=c.pre_memory[r];return `<article class="panel"><div class="personhead"><div class="avatar">${r}</div><div><h3>玩家 ${r}</h3><div class="personid">匿名 ID ${esc(c[r])} · ${esc(styles[p.play_style]??p.play_style)}</div></div></div><div class="row"><span class="muted">游戏兴趣</span><b>${num(p.interest,2)}</b></div><div class="tinybar"><i style="width:${Math.max(0,Math.min(100,p.interest*100))}%"></i></div><div class="row"><span class="muted">疲劳 / 信任</span><span>${num(p.fatigue,2)} / ${num(p.trust,2)}</span></div><div class="row"><span class="muted">角色偏好</span><span>${esc(roles[p.role_preference]??p.role_preference)}</span></div><div class="row"><span class="muted">可用时间</span><span>${p.availability.length?p.availability.map(s=>esc(slot(c,s))).join(' · '):'无'}</span></div><div class="memory">冻结合成记忆：${esc(m.successes)} 次顺利活动 · ${esc(m.conflicts)} 次冲突<br>偏好 ${esc((p.favorite_genres??[]).join(' / '))}</div></article>`}
function choose(action){selectedAction=action;renderLab()}
function renderLab(){const c=current();if(!c)return;let a=c.actions.find(x=>x.action===selectedAction)??c.actions[0];selectedAction=a.action;$('game').textContent=c.game.name;$('personas').innerHTML=persona(c,'u')+persona(c,'v');$('actions').innerHTML=c.actions.map(x=>`<button data-action="${esc(x.action)}" class="${x.action===a.action?'active':''}" aria-pressed="${x.action===a.action}">${actionNames[x.action]}</button>`).join('');$('actions').querySelectorAll('button').forEach(b=>b.onclick=()=>choose(b.dataset.action));
$('responses').innerHTML=a.decisions.length?a.decisions.map(d=>`<div class="response"><div class="avatar" style="width:30px;height:30px;font-size:13px">${d.role}</div><div><span class="decision">${decisions[d.decision]}</span><p class="reason">${esc(d.reason)}</p><div class="terms">${esc(slot(c,d.slot))} · ${d.difficulty==='easy'?'简单':'普通'} · ${esc(roles[d.role_choice])} · 偏好反馈 ${num(d.preference_satisfaction,2)}</div></div></div>`).join(''):'<div class="empty">保持外部选项，本动作没有联系任何玩家。</div>';
const contacted=new Set(a.decisions.map(d=>d.role));if(a.action!=='none'&&contacted.size<2)$('responses').innerHTML+=`<p class="footnote">${['u','v'].filter(r=>!contacted.has(r)).join(' / ')} 未被接触，因此没有回应记录。</p>`;
$('callnote').textContent=`原始生成 ${a.calls} 次请求 · ${a.tokens.toLocaleString()} tokens · ${num(a.seconds,2)} s · 当前浏览新增 0 次调用`;
$('states').innerHTML=stateNames.map((name,i)=>`<div class="state ${i===a.state?'selected':''}"><b>S${i}</b>${name}</div>`).join('');$('truth').textContent=num(a.y);$('prediction').textContent=num(a.prediction);$('error').textContent='绝对误差 '+num(Math.abs(a.y-a.prediction));$('cost').textContent=num(a.cost);
const lines=[['过程适配 G','G'],['偏好达成 A','A'],['协商评分 C','C']];$('breakdown').innerHTML=lines.map(([label,k])=>`<tr><td>${label}</td><td>${num(a.components.u?.[k])}</td><td>${num(a.components.v?.[k])}</td></tr>`).join('')+`<tr><td><b>合成体验 E</b></td><td><b>${num(a.experiences.u)}</b></td><td><b>${num(a.experiences.v)}</b></td></tr>`;
$('actiontable').innerHTML=c.actions.map(x=>`<tr class="${x.action===a.action?'chosen':''}"><td><button class="pill" data-action="${x.action}">${actionNames[x.action]}</button></td><td>${stateNames[x.state]}</td><td>${num(x.y)}</td><td>${num(x.prediction)}</td><td>${num(Math.abs(x.prediction-x.y))}</td></tr>`).join('');$('actiontable').querySelectorAll('button').forEach(b=>b.onclick=()=>choose(b.dataset.action));}
function renderModels(){const split=$('metricSplit').value,variants=D.summary.variants??[],main=variants.find(v=>v.variant==='tabm8'),m=main?.by_split?.[split]??{};$('metrics').innerHTML=[['测试情境',m.n_contexts,'完整动作分组'],['TabM-style K=8 · RMSE',num(m.rmse),'收益回归误差'],['Top-1 命中',pct(m.context_macro_top1),'按情境平均'],['排序准确率',pct(m.context_macro_pairwise_accuracy),'排除真实收益并列']].map(([k,v,s])=>`<div class="panel metric"><span class="muted" style="font-size:11px">${k}</span><strong>${v??'—'}</strong><span class="muted" style="font-size:11px">${s}</span></div>`).join('');$('modelrows').innerHTML=variants.map(v=>{const x=v.by_split?.[split],u=v.allocation?.by_split?.[split]?.milp?.mean_market_net_utility_per_user;if(!x)return '';return `<tr class="${v.variant==='tabm8'?'chosen':''}"><td>${esc(v.variant)}</td><td>${num(x.mae)}</td><td>${num(x.rmse)}</td><td>${pct(x.context_macro_top1)}</td><td>${pct(x.context_macro_pairwise_accuracy)}</td><td>${num(u)}</td></tr>`}).join('');$('modelnotes').textContent=`HGB：${D.summary.HGB??'未记录'}；P-TabM：${D.summary.P_TabM??'未记录'}。正式设备：${D.summary.formal_device??'未记录'}，seed=${D.summary.seed}。`}
function renderEvidence(){const a=D.audits,g=a.generation??{},r=a.cache_replay??{};$('audits').innerHTML=[['冻结规模',`${D.counts.all_contexts} 个情境 / ${D.counts.all_actions} 条动作标签`],['页面覆盖',`${D.counts.test_contexts} 个测试情境 / ${D.counts.test_actions} 条已保存预测`],['首次生成调用',g.frozen_generation_cost?.calls===undefined?'未记录':`${g.frozen_generation_cost.calls} 次`],['离线重放新调用',r.teacher_metrics?.calls===undefined?'未记录':`${r.teacher_metrics.calls} 次（${r.status}）`],['结构化修复',g.schema_repair_calls===undefined?'未记录':`${g.schema_repair_calls} 次`],['不可用时间的接受回应',g.unavailable_accepts===undefined?'未记录':`${g.unavailable_accepts} 次；由环境约束结算`]].map(([k,v])=>`<div class="row"><span class="muted">${k}</span><span>${esc(v)}</span></div>`).join('');$('auditjson').textContent=JSON.stringify(a,null,2);$('sources').innerHTML=D.sources.map(s=>`<div class="ruleitem"><h3>${esc(s.path)}</h3><div class="code">SHA-256 ${s.sha256}</div></div>`).join('')}
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-tab]').forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-selected',x===b?'true':'false')});['lab','models','evidence'].forEach(id=>$(id).hidden=id!==b.dataset.tab)});$('split').onchange=fillContexts;$('context').onchange=renderLab;$('metricSplit').onchange=renderModels;fillContexts();renderModels();renderEvidence();
</script></body></html>'''


def export_demo(root, output=None):
    root = Path(root).resolve()
    payload = build_payload(root)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Embedded JSON must not be able to close its script element.
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    output = Path(output).resolve() if output else root / "demo/index.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".html.tmp")
    temp.write_text(HTML.replace("__PAYLOAD__", encoded), encoding="utf-8")
    temp.replace(output)
    return {"output": str(output), "bytes": output.stat().st_size, "sha256": sha256(output), **payload["counts"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_demo(args.root, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
