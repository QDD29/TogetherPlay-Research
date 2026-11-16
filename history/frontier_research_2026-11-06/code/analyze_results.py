"""Aggregate the frozen TogetherPlay screening, including incomplete snapshots.

Only persisted predictions/metrics are read. This script does not fit models or
perform model inference. The resampling intervals are descriptive, conditional
on the fixed synthetic world, protocol-declared optimization seed, and
overlapping users. Historical runs with other seeds remain outside this study.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parent.parent
GROUP = ["family", "model", "condition", "graph", "regime", "risk"]
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 17


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def finite_or_none(value):
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def expected_runs(protocol):
    rows = []
    for family in protocol["families"]:
        tasks = [(model, condition, "base") for condition in ("original", "mixed")
                 for model in protocol["models"]]
        tasks += [("tabm8", "mixed", graph) for graph in ("social", "shuffled_social")]
        if family == "coordination":
            tasks += [("tabm8", "resampled", "base")]
        for model, condition, graph in tasks:
            for seed in protocol["training_seeds"]:
                rows.append(f"{family}__{model}__{condition}__{graph}__s{seed}")
    assert len(rows) == protocol["planned_runs"]
    return set(rows)


def read_snapshot(study, protocol):
    ledger = study / "results/runs.jsonl"
    text = ledger.read_text(encoding="utf-8") if ledger.exists() else ""
    lines, records, ignored_tail = text.splitlines(), [], False
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not text.endswith("\n"):
                ignored_tail = True
            else:
                raise
    all_ids = [row["run"] for row in records]
    assert len(all_ids) == len(set(all_ids)), "Duplicate run IDs in ledger"
    allowed_seeds = set(protocol["training_seeds"])
    included = [row for row in records if int(row["seed"]) in allowed_seeds]
    historical = [row for row in records if int(row["seed"]) not in allowed_seeds]
    archived_ledger = study / "history/superseded_multiseed/results/runs.jsonl"
    archived = ([json.loads(line) for line in archived_ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
                if archived_ledger.exists() else [])
    # Entire old protocol is excluded, including its seed-17 runs: the user
    # also requested a unified random source and the study was restarted.
    excluded = historical + archived
    ids = [row["run"] for row in included]
    expected = expected_runs(protocol)
    assert set(ids) <= expected, "Ledger contains an undeclared run within the declared seeds"
    passed = [row for row in included if row["status"] == "PASS"]
    failed = [row for row in included if row["status"] != "PASS"]
    metrics = {}
    candidate_actions = {}
    for record in passed:
        run = record["run"]
        path = study / "results/runs" / run / "market_metrics.csv"
        assert sha(path) == record["metrics_sha256"], f"Metrics hash mismatch: {run}"
        # 'null' is a real simulator family, not a missing-value token.
        frame = pd.read_csv(path, keep_default_na=False)
        assert set(frame["run"]) == {run} and set(frame["family"]) == {record["family"]}
        assert set(frame["regime"]) == {"A", "B"}
        assert not frame.duplicated(["regime", "risk", "market"]).any()
        risks = protocol["risk_lambdas"] if record["model"] == "tabm8" else [0.0]
        assert set(frame["risk"]) == set(risks)
        count = protocol["markets_per_regime"]
        for _, block in frame.groupby(["regime", "risk"], dropna=False):
            assert set(block["market"]) == set(range(count)), f"Missing markets: {run}"
        numeric = frame.select_dtypes(include="number")
        assert np.isfinite(numeric.to_numpy()).all(), f"Non-finite metrics: {run}"
        assert (frame["users"] > 0).all() and (frame["active_rows"] > 0).all()
        assert np.allclose(frame["net_per_user"], frame["expected_sum"] / frame["users"], atol=1e-12)
        # Replay saved selection indices only: no model inference or new fit.
        diagnostics = []
        with np.load(path.parent / "predictions.npz") as predictions:
            for row in frame.itertuples(index=False):
                key = (row.regime,int(row.market))
                if key not in candidate_actions:
                    with np.load(study / "cache" / f"{row.regime}_{int(row.market):03}.npz") as candidates:
                        candidate_actions[key] = candidates["a"].copy()
                actions = candidate_actions[key]
                ids = predictions[f"{row.regime}_{int(row.market):03}_selected_risk{float(row.risk)}"]
                assert len(ids) == row.actions and len(np.unique(ids)) == len(ids)
                assert np.all((ids>=0)&(ids<len(actions)))
                chosen = actions[ids]
                assert np.all(chosen>0)
                personal = int((chosen==1).sum())
                joint = int((chosen>=2).sum())
                invitations = int(np.isin(chosen,[2,3]).sum())
                dual_exposure = int(np.isin(chosen,[4,5]).sum())
                assigned = personal+2*joint
                assert assigned <= row.users
                assert personal+invitations+2*dual_exposure == row.exposures
                diagnostics.append(dict(personal_selected_actions=personal,joint_selected_actions=joint,
                                        invitation_selected_actions=invitations,dual_exposure_selected_actions=dual_exposure,
                                        joint_assigned_users=2*joint,assigned_users=assigned,
                                        unassigned_users=int(row.users)-assigned))
        frame = pd.concat([frame.reset_index(drop=True),pd.DataFrame(diagnostics)],axis=1)
        metrics[run] = frame
    status = "COMPLETE" if len(passed) == protocol["planned_runs"] and not failed else "PARTIAL"
    metadata = dict(
        status=status, planned_runs=protocol["planned_runs"], passed_runs=len(passed),
        failed_runs=len(failed), ledger_records=len(records), included_ledger_records=len(included),
        declared_training_seeds=sorted(allowed_seeds),world_seed=protocol["world_seed"],
        historical_excluded_runs=len(excluded),
        historical_excluded_pass_runs=sum(row["status"]=="PASS" for row in excluded),
        historical_excluded_seeds=sorted(set(int(row["seed"]) for row in excluded)),
        current_ledger_excluded_runs=len(historical),archived_protocol_excluded_runs=len(archived),
        archived_ledger_sha256=(sha(archived_ledger) if archived_ledger.exists() else None),
        historical_exclusion_reason="User requested a fixed seed17 and unified random source. The whole prior protocol, including its old seed17 results, was archived without filtering by outcome and excluded. Current metrics use only the new protocol's declared seed.",
        missing_runs=sorted(expected - set(ids)), failures=failed,
        ignored_incomplete_ledger_tail=ignored_tail,
        snapshot_utc=datetime.now(timezone.utc).isoformat(),
        snapshot_ledger_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        protocol_sha256=sha(study / "protocol.json"), script_sha256=sha(Path(__file__)),
    )
    return passed, metrics, metadata


def summarize_run(record, frame):
    rows = []
    for (regime, risk), block in frame.groupby(["regime", "risk"], sort=True, dropna=False):
        users = int(block["users"].sum())
        total = float(block["expected_sum"].sum())
        active = int(block["active_rows"].sum())
        nonmp = int(block["nonmp_rows"].sum())
        actions = int(block["actions"].sum())
        negatives = int(block["negative_selected_actions"].sum())
        joint = int(block["joint_selected_actions"].sum())
        assigned = int(block["assigned_users"].sum())
        net = block["expected_sum"].to_numpy() / block["users"].to_numpy()
        quantiles = np.quantile(net, [.05, .5, .95])
        row = {key:record[key] for key in ("run", "family", "model", "condition", "graph", "seed")}
        row.update(
            regime=regime, risk=float(risk), markets=len(block), user_opportunities=users,
            total_expected=total, net_per_user=total/users,
            market_net_mean=float(net.mean()), market_net_p05=float(quantiles[0]),
            market_net_p50=float(quantiles[1]), market_net_p95=float(quantiles[2]),
            negative_net_markets=int((net < 0).sum()),
            active_rows=active, rmse=float(np.sqrt(block["squared_error_sum"].sum()/active)),
            mae=float(block["absolute_error_sum"].sum()/active), nonmp_rows=nonmp,
            nonmp_rmse=(float(np.sqrt(block["nonmp_squared_error_sum"].sum()/nonmp)) if nonmp else None),
            oracle_greedy_net_per_user=float(block["oracle_greedy_sum"].sum()/users),
            truth_greedy_minus_model_per_user=float((block["oracle_greedy_sum"].sum()-total)/users),
            selected_actions=actions, negative_selected_actions=negatives,
            negative_selected_action_rate=ratio(negatives,actions),
            personal_selected_actions=int(block["personal_selected_actions"].sum()),
            joint_selected_actions=joint,joint_action_fraction=ratio(joint,actions),
            invitation_selected_actions=int(block["invitation_selected_actions"].sum()),
            dual_exposure_selected_actions=int(block["dual_exposure_selected_actions"].sum()),
            joint_assigned_users=int(block["joint_assigned_users"].sum()),
            joint_assignment_user_fraction=float(block["joint_assigned_users"].sum()/users),
            assigned_users=assigned,assigned_user_fraction=float(assigned/users),
            unassigned_users=int(block["unassigned_users"].sum()),
            exposures=int(block["exposures"].sum()), budget=int(block["budget"].sum()),
            exposure_utilization=ratio(block["exposures"].sum(),block["budget"].sum()),
            conflicts=int(block["conflicts"].sum()),
            budget_violation_markets=int((block["exposures"] > block["budget"]).sum()),
            negative_action_count_violations=int((block["negative_selected_actions"] > block["actions"]).sum()),
            parameters=int(record["parameters"]), fit_seconds=float(record["fit_seconds"]),
            selected_epoch=int(record["selected_epoch"]), validation_rmse=float(record["validation_rmse"]),
            peak_cuda_allocated_bytes=int(record["peak_cuda_allocated_bytes"]),
            swap_error=float(record["swap_error"]),
        )
        rows.append(row)
    return rows


def aggregate_seeds(by_seed, seeds):
    exclude = set(GROUP + ["run", "seed"])
    metrics = [column for column in by_seed.columns if column not in exclude]
    rows = []
    for key, block in by_seed.groupby(GROUP, sort=True, dropna=False):
        row = dict(zip(GROUP, key))
        present = sorted(int(seed) for seed in block["seed"])
        assert len(present) == len(set(present))
        row.update(seed_count=len(present), seeds="|".join(map(str,present)),
                   complete_seeds=(present == sorted(seeds)))
        for metric in metrics:
            values = pd.to_numeric(block[metric], errors="raise")
            row.update({f"{metric}_mean":finite_or_none(values.mean()),
                        f"{metric}_std":finite_or_none(values.std(ddof=1)),
                        f"{metric}_min":finite_or_none(values.min()),
                        f"{metric}_max":finite_or_none(values.max())})
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_specs(protocol):
    specs = []
    for family in protocol["families"]:
        for model in protocol["models"]:
            specs.append((family, f"coverage__{model}", (model,"mixed","base"), (model,"original","base")))
        for model in protocol["models"]:
            if model != "tabm8":
                specs.append((family, f"architecture__{model}_vs_tabm8", (model,"mixed","base"), ("tabm8","mixed","base")))
        specs += [
            (family,"social_vs_shuffled",("tabm8","mixed","social"),("tabm8","mixed","shuffled_social")),
            (family,"social_vs_base",("tabm8","mixed","social"),("tabm8","mixed","base")),
        ]
        if family == "coordination":
            specs.append((family,"resampled_vs_original",("tabm8","resampled","base"),("tabm8","original","base")))
    return specs


def compare(metrics, protocol, metadata):
    comparisons = []
    for family, name, treatment, control in comparison_specs(protocol):
        for regime in ("B", "A"):
            label = f"{family}/{name}/{regime}/risk=0"
            present, missing, nums, rosters, seed_rows = [], [], [], [], []
            for seed in protocol["training_seeds"]:
                tid = "__".join((family,*treatment,f"s{seed}"))
                cid = "__".join((family,*control,f"s{seed}"))
                if tid not in metrics or cid not in metrics:
                    missing.append(seed)
                    continue
                left = metrics[tid].query("regime == @regime and risk == 0").sort_values("market")
                right = metrics[cid].query("regime == @regime and risk == 0").sort_values("market")
                for field in ("market","users","candidates","active_rows","nonmp_rows","budget"):
                    assert np.array_equal(left[field].to_numpy(),right[field].to_numpy()), f"Unpaired {field}: {label}"
                denominator = left["users"].to_numpy(dtype=float)
                numerator = left["expected_sum"].to_numpy(dtype=float)-right["expected_sum"].to_numpy(dtype=float)
                delta = float(numerator.sum()/denominator.sum())
                seed_rows.append(dict(seed=seed, treatment_run=tid, control_run=cid,
                                      delta_net_per_user=delta,
                                      treatment_net_per_user=float(left["expected_sum"].sum()/denominator.sum()),
                                      control_net_per_user=float(right["expected_sum"].sum()/denominator.sum()),
                                      unweighted_mean_market_delta=float(np.mean(numerator/denominator))))
                present.append(seed)
                nums.append(numerator)
                rosters.append(denominator)
            entry = dict(id=label,family=family,comparison=name,regime=regime,risk=0.0,
                         treatment=dict(zip(("model","condition","graph"),treatment)),
                         control=dict(zip(("model","condition","graph"),control)),
                         direction="treatment minus control; positive means greater expected net utility",
                         seed_count=len(present),missing_seeds=missing,per_seed=seed_rows,
                         status="COMPLETE" if not missing else "PARTIAL")
            if not present:
                entry["status"] = "UNAVAILABLE"
                comparisons.append(entry)
                continue
            assert all(np.array_equal(rosters[0],roster) for roster in rosters[1:])
            denominator = rosters[0]
            # For the current protocol this is the fixed optimization seed 17.
            # Resample whole paired markets, preserving the weighted endpoint.
            numerator = np.mean(np.stack(nums),axis=0)
            point = float(numerator.sum()/denominator.sum())
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            indices = rng.integers(0,len(numerator),size=(BOOTSTRAPS,len(numerator)))
            draws = numerator[indices].sum(1)/denominator[indices].sum(1)
            interval = np.quantile(draws,[.025,.975])
            seed_deltas = np.asarray([row["delta_net_per_user"] for row in seed_rows])
            entry.update(
                paired_markets=len(numerator), user_opportunities=int(denominator.sum()),
                delta_net_per_user=point,
                seed_delta_mean=float(seed_deltas.mean()),
                seed_delta_std=(float(seed_deltas.std(ddof=1)) if len(seed_deltas)>1 else None),
                seed_delta_min=float(seed_deltas.min()),seed_delta_max=float(seed_deltas.max()),
                unweighted_mean_market_delta=float(np.mean(numerator/denominator)),
                paired_market_bootstrap_interval_95=[float(interval[0]),float(interval[1])],
                bootstrap_replicates=BOOTSTRAPS,bootstrap_seed=BOOTSTRAP_SEED,
                per_market=[dict(market=int(i),users=int(n),mean_seed_delta_sum=float(d),
                                 mean_seed_delta_per_user=float(d/n))
                            for i,n,d in zip(left["market"],denominator,numerator)],
            )
            assert np.isclose(entry["delta_net_per_user"],entry["seed_delta_mean"])
            comparisons.append(entry)
    return dict(
        metadata=metadata,
        estimand="sum(expected net utility) / sum(roster users), using only the protocol-declared optimization seed",
        interval_interpretation=("2000 paired-market percentile resamples with RNG seed 17, conditional on the fixed proxy world, "
                                 "fixed optimization seed 17, and observed overlapping users. These are descriptive market-resampling intervals, "
                                 "not population confidence intervals, cross-optimization-seed uncertainty, independent-world uncertainty, "
                                 "or simultaneous multiple-comparison intervals. No training-seed robustness is estimated."),
        selection_rule="All predeclared contrasts at risk=0; risk curves are retained in seed and aggregate tables. No test-selected lambda or winner.",
        comparisons=comparisons,
    )


def markdown_summary(aggregate, paired, metadata):
    lines = ["# 前沿初筛结果快照", "",
             f"状态：**{metadata['status']}**；成功 {metadata['passed_runs']} / {metadata['planned_runs']} 次拟合；失败 {metadata['failed_runs']} 次。",
             f"旧协议与未声明种子的结果完整保留，本轮排除 {metadata['historical_excluded_runs']} 次（其中旧协议归档 {metadata['archived_protocol_excluded_runs']} 次，包括旧 seed17）。统一随机源后整体重跑，排除依据是用户修改协议，不按结果择优。",
             "", "主任务是面向游戏社交属性的游戏—玩伴联合推荐，同时回答玩什么与和谁玩。下表并列呈现联合决策收益与双人动作覆盖；个人候选误差是辅助诊断，不能取代主任务。",
             "", f"本轮优化种子固定为 {metadata['declared_training_seeds']}。收益按总期望净收益 / 总 roster 人次计算；RMSE、MAE 按候选数汇总。不估计跨优化种子的稳定性。",
             "市场 p05/p50/p95 是每个市场净收益分布的描述分位数，不是置信区间。", "",
             "## Coordination / B，固定 risk = 0", "",
             "| 模型 | 数据 | 图 | 优化种子 | 每人净收益 | 双人分配玩家占比 | 候选 RMSE | 参数 |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    def number(value,digits=5):
        return "—" if value is None or pd.isna(value) else f"{value:.{digits}f}"
    if not aggregate.empty:
        selected = aggregate[(aggregate.family=="coordination")&(aggregate.regime=="B")&(aggregate.risk==0)]
        for _, row in selected.iterrows():
            lines.append(f"| {row.model} | {row.condition} | {row.graph} | {row.seeds} | {number(row.net_per_user_mean)} | {row.joint_assignment_user_fraction_mean:.2%} | {number(row.rmse_mean)} | {int(row.parameters_mean)} |")
    lines += ["", "## Coordination / B 配对差值", "",
              "正值表示前者收益更高。区间使用 seed=17 的 2000 次配对市场重采样，条件于固定模拟世界和固定优化种子17；用户重复出现，不能解释为跨种子、人群或独立世界置信区间。", "",
              "| 对比 | 每人净收益差 | 95% 条件市场重采样区间 |",
              "|---|---:|---|"]
    for item in paired["comparisons"]:
        if item["family"]=="coordination" and item["regime"]=="B" and item["seed_count"]:
            interval = item["paired_market_bootstrap_interval_95"]
            lines.append(f"| {item['comparison']} | {item['delta_net_per_user']:.5f} | [{interval[0]:.5f}, {interval[1]:.5f}] |")
    lines += ["", "双人动作包括邀请、独立双曝光及联动推荐。每个双人动作占用两名玩家；邀请消耗一次曝光，独立双曝光与联动消耗两次。双人分配玩家占比 = 2 × 双人动作数 / roster 人次，表示计划分配覆盖，不代表实际接受或共同游玩成功率。诊断直接回放已保存的选中索引，未新增模型推理。",
              "", "所有机制、A/B 两种市场、单人候选误差和风险全曲线见 CSV。风险 λ 未经测试选择，分支标准差未经校准。真值贪心差不是严格最优 regret，可以为负。",
              "", "混合训练同时改变候选支持、动作/上下文分布与反馈实现；不能把全部增益归因于单一覆盖因素。真实/置乱图对照保留度数多重集，但不保持每个用户度数。",
              "", "本次使用真实拥有/好友结构上的合成响应与体验。结果不代表真实线上留存、因果效应或前沿最优性能。", ""]
    constraint_bad = int(((aggregate.conflicts_max>0)|(aggregate.budget_violation_markets_max>0)|
                          (aggregate.negative_action_count_violations_max>0)).sum())
    swap_max = float(aggregate.swap_error_max.max())
    lines += ["## 质量结论", "",
              f"已纳入的 {metadata['passed_runs']} 次拟合均通过台账与指标文件哈希核对、A/B市场完整性及候选配对检查。约束违规汇总单元 {constraint_bad} 个，最大角色交换误差 {swap_max:g}。双人覆盖诊断同时核对选中动作数、用户占用人数与曝光预算计数。",
              ("本轮81次预定拟合已齐全，可据此汇报固定seed17的完整结果。" if metadata["status"]=="COMPLETE" else "当前仍为部分结果快照，不能据此宣称整轮实验已完成。"),
              "工程核验通过与模块收益提高是不同判断。新增结构、混合训练或社交模块的负结果同样保留；主结论必须来自游戏—玩伴联合决策收益及其双人分配行为，不能仅凭单人候选误差或演示效果宣称方法有效。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study",type=Path,default=STUDY)
    parser.add_argument("--require-complete",action="store_true")
    args = parser.parse_args()
    study = args.study.resolve()
    protocol = json.loads((study/"protocol.json").read_text(encoding="utf-8"))
    records,metrics,metadata = read_snapshot(study,protocol)
    if args.require_complete and metadata["status"] != "COMPLETE":
        raise RuntimeError(f"Only {metadata['passed_runs']} / {metadata['planned_runs']} fits passed; refused to label partial results complete")
    if not records:
        raise RuntimeError("No completed PASS runs are available")
    rows = [row for record in records for row in summarize_run(record,metrics[record["run"]])]
    by_seed = pd.DataFrame(rows).sort_values(GROUP+["seed"])
    aggregate = aggregate_seeds(by_seed,protocol["training_seeds"])
    paired = compare(metrics,protocol,metadata)
    out = study/"results"
    by_seed.to_csv(out/"summary_by_seed.csv",index=False)
    aggregate.to_csv(out/"summary_aggregate.csv",index=False)
    write_json(out/"paired_comparisons.json",paired)
    (out/"analysis_summary.md").write_text(markdown_summary(aggregate,paired,metadata),encoding="utf-8")
    metadata.update(summary_seed_rows=len(by_seed),summary_aggregate_rows=len(aggregate),
                    complete_comparisons=sum(item["status"]=="COMPLETE" for item in paired["comparisons"]),
                    total_comparisons=len(paired["comparisons"]),
                    constraint_violation_rows=int(((by_seed.conflicts>0)|(by_seed.budget_violation_markets>0)|
                                                   (by_seed.negative_action_count_violations>0)).sum()),
                    maximum_swap_error=float(by_seed.swap_error.max()),
                    output_hashes={name:sha(out/name) for name in ("summary_by_seed.csv","summary_aggregate.csv","paired_comparisons.json","analysis_summary.md")})
    write_json(out/"analysis_manifest.json",metadata)
    print(json.dumps({key:metadata[key] for key in ("status","passed_runs","planned_runs","failed_runs","historical_excluded_runs",
                                                  "summary_seed_rows","summary_aggregate_rows","complete_comparisons",
                                                  "total_comparisons","constraint_violation_rows","maximum_swap_error")},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
