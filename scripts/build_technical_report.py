#!/usr/bin/env python3
"""Build source-backed Chinese reports only after the recorded run is complete.

No training, result selection or performance measurement is performed here.
Missing required evidence raises an error; optional audit gaps are printed as
NOT VERIFIED rather than being silently promoted to a pass.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
FAMILY_ZH = {"null": "无额外共同体验", "fixed": "固定陪伴", "similarity": "节奏相似", "complement": "能力互补",
             "skill": "技能匹配", "coordination": "时间协调", "conflict": "非对称冲突", "threshold": "能力门槛"}
MODEL_ZH = {"plain_mlp": "普通MLP", "symmetric_mlp": "对称MLP", "tabm1": "TabM式 K=1", "tabm4": "TabM式 K=4",
            "tabm8": "TabM式 K=8", "tabm16": "TabM式 K=16", "independent_ensemble": "独立MLP集成", "hgb": "HGB",
            "tabm1_width48": "TabM式 K=1 宽48", "symmetric_mlp_width48": "对称MLP 宽48", "personal_only": "仅个人动作", "fixed_partner": "固定玩伴", "invite_only": "邀请动作受限",
            "double_only": "双侧动作受限", "milp": "同预测器MILP", "oracle": "模拟真值MILP", "no_recommendation": "不推荐"}
MODEL_ZH['original_tabm8'] = '原TabM8（新事件同池）'
MODE_ZH = {"ordinary": "普通", "cold_factorized": "因子化冷缓存", "hot_factorized": "因子化热缓存"}


def read_json(path: Path, optional=False):
    if optional and not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path, optional=False):
    if optional and not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def number(value, default=None):
    if value is None or value == "":
        return default
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def fmt(value, digits=6):
    v = number(value)
    return "未记录" if v is None else f"{v:.{digits}f}"


def percent(value):
    v = number(value)
    return "未定义" if v is None else f"{v:+.2f}%"


def integer(value):
    v = number(value)
    return "未记录" if v is None else f"{int(v):,}"


def short(path: Path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def status(record):
    if record is None:
        return "NOT VERIFIED（当前没有记录）"
    if "status" in record:
        return str(record["status"])
    if "success" in record:
        return "PASS" if record["success"] is True else "FAIL"
    return "已有记录；未提供判定字段"


def row_where(rows, **filters):
    matches = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in filters.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one result row for {filters}; found {len(matches)}")
    return matches[0]


def table(headers, rows):
    def cell(v):
        return str(v).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(cell, headers)) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(cell, r)) + " |" for r in rows])


def source_note(*paths):
    return "证据：" + "；".join(f"`{p}`" for p in paths) + "。"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def evidence_block(root):
    specs = [
        ("真实数据全量核对", "audit/data_restore.json", "check_groups_executed"),
        ("模型与因子化功能测试", "audit/model_functional_tests.json", "tests_run"),
        ("模拟与协议测试", "audit/protocol_tests.json", "tests_run"),
        ("个人推荐独立复算", "audit/new_backbone_independent.json", "user_metric_rows_recomputed"),
        ("严格加性负控制", "audit/strict_additive_control.json", "markets"),
        ("新市场独立核验", "audit/new_market_independent_verification.json", "aggregate_method_rows"),
        ("新检查点独立回放", "audit/new_checkpoint_replay.json", "candidate_prediction_rows"),
        ("公开推理回放", "audit/new_model_replay.json", "rows"),
        ("冻结配置从初始化重训", "audit/frozen_configuration_refit.json", "rows"),
        ("完整新运行独立核验", "audit/new_run_verification.json", None),
    ]
    result = []
    for label, path, key in specs:
        d = read_json(root / path, optional=True)
        scope = integer(d.get(key)) if d and key else "见原记录"
        result.append((label, status(d), scope, path))
    return result


def evidence_conclusion(contrast, has_confirmed_defect=False):
    delta, relative = float(contrast["difference"]), number(contrast.get("relative_percent"))
    low, high = float(contrast["ci_low"]), float(contrast["ci_high"])
    direction = "高" if delta > 0 else "低" if delta < 0 else "相同"
    text = f"测试模拟期望净效用相对同输入对称MLP的点估计{direction} {abs(delta):.6f}"
    if relative is not None:
        text += f"（相对变化 {relative:+.2f}%）"
    text += f"；按市场配对重采样的95%区间为 [{low:.6f}, {high:.6f}]。"
    if low <= 0 <= high:
        text += "区间跨越零，不能把该点估计写成稳定的收益。"
    elif low > 0 and has_confirmed_defect:
        text += "区间位于零以上，但该冻结实现存在已确认的训练覆盖与恒定列处理缺陷；这里只保留V1的描述性差异，不能据此单独归因于TabM集成机制。"
    elif low > 0:
        text += "区间位于零以上，只支持当前固定模拟世界和训练种子下的条件性正向结果。"
    else:
        text += "区间位于零以下，本轮主比较不支持TabM式评分器优于对称MLP。"
    return text


def build_guard_sections(root: Path):
    """Keep post-test repair and its measurements separate from frozen V1."""
    protocol_path = 'audit/constant_guard_protocol.json'
    protocol = read_json(root/protocol_path,optional=True)
    if protocol is None:
        return [], set()
    sources={protocol_path}
    sections=[];add=sections.append
    add("## 14. 事后工程修复补充研究：训练恒定方向屏蔽\n\n"
        "本节是发现V1缺陷后启动的一次补充研究。必须区分三类证据：前文的原冻结V1运行、已查看原测试后的单列输入诊断探针、下述预先冻结修复规则后的新模拟事件评价。"
        "补充研究不具备对最初V1测试未知的地位，也不覆盖或替换原主表。\n\n"
        f"补充研究标识为 `{protocol['study_id']}`；协议在guard检查点和新事件生成前写定，当前记录状态为 `{protocol['status']}`。"
        "干预只有一个确定性的训练期规则：把有效反馈训练行及其原始玩家交换形式合起来，找出严格恒定、且在原保存标准化下均为精确零的坐标；不采用近恒定阈值，不读取测试标签来确定屏蔽列表。\n\n"
        "神经模型仅将第一层W的这些列置零：TabM修改共享W，独立集成逐成员处理；r、s、偏置、后续层、均值、尺度及结构不变。HGB检查点逐字节复制，另检查恒定列中和对其预测无影响。"
        "这不是从初始化重训，没有优化器更新，也没有重新选择模型、超参数、策略、分支数或随机种子。原选定TabM8及各模型V1策略继续固定。\n\n"
        "训练和逐行预测验证上的输出保持不变，不代表24个策略验证市场不变：后者包含非多人个人候选，屏蔽会改变这些预测及分配。"
        "因此这是固定系统的一次修复验证，不能称为重新调优后最好的guard系统。零方差方向被移除后，非多人游戏内容、嵌入与动作分布的训练覆盖缺口仍然存在。\n\n"+
        source_note(protocol_path,'scripts/constant_feature_guard.py'))
    application_path='audit/constant_guard_application.json'
    application=read_json(root/application_path,optional=True)
    test_path='audit/constant_guard_tests.json';tests=read_json(root/test_path,optional=True)
    if tests is not None:sources.add(test_path)
    if application is None:
        add("### 14.1 修复检查点与前向不变验收\n\nNOT VERIFIED：当前报告生成时尚无完整的修复应用审计；协议存在不代表检查点已经成功生成。")
    else:
        sources.add(application_path)
        records=application.get('records',[])
        neural=[r for r in records if r.get('modified_parameters')]
        def maximum(key):
            values=[number(r.get(key)) for r in records if number(r.get(key)) is not None]
            return max(values) if values else None
        masks=sorted({tuple(r.get('mask',[])) for r in records})
        audit_rows=[('结构测试',status(tests),integer(tests.get('tests')) if tests else '未记录'),
                    ('修复应用',status(application),f"{len(records)} 个模型评价标识"),
                    ('神经模型标识','已记录',integer(application.get('neural_identities'))),
                    ('逐字节复制HGB标识','已记录',integer(application.get('hgb_identities'))),
                    ('训练平均输出最大差','数值',fmt(maximum('training_max_abs_difference'),9)),
                    ('训练分支输出最大差','数值',fmt(maximum('training_max_member_abs_difference'),9)),
                    ('逐行验证平均输出最大差','数值',fmt(maximum('prediction_validation_max_abs_difference'),9)),
                    ('逐行验证分支输出最大差','数值',fmt(maximum('prediction_validation_max_member_abs_difference'),9)),
                    ('修复权重vs显式归一化屏蔽最大分支差','数值',fmt(maximum('weight_projection_vs_normalization_mask_max_member_abs_difference'),9)),
                    ('修复检查点普通/因子化最大分支差','数值',fmt(maximum('factorized_max_member_abs_difference'),9))]
        add("### 14.1 修复检查点与前向不变验收\n\n"+table(['检查项目','记录状态/类型','实际范围或最大差'],audit_rows)+"\n\n"
            f"各记录的屏蔽坐标集合为 `{masks}`；判定阈值为 {protocol['equality_tolerance']:.0e}。"
            "因子化验收使用新缓存，包含原逐行预测验证输入及已暴露V1市场的非多人个人候选和不推荐行；这里仍是软件一致性验收，不是新holdout效果。"
            "原模型与guard模型的参数形状相同，名义参数数量不因置零而减少；这些恒定方向不再对输出产生贡献。\n\n"+
            source_note(application_path,test_path))
    holdout=protocol['holdout']
    add("### 14.2 新事件评价设计与范围\n\n"+table(['项目','冻结规则'],[
        ('机制及划分',f"{len(protocol['family_order'])} 种机制 × A/B"),
        ('每条件市场数',holdout['markets_per_family_regime']),
        ('预定市场总数',holdout['expected_markets']),
        ('A候选随机流',holdout['candidate_seed_A']),('B候选随机流',holdout['candidate_seed_B']),
        ('执行反馈随机流',holdout['execute_seed']),('世界种子',holdout['world_seed']),
        ('配对重采样',f"{protocol['bootstrap']['resamples']} 次；单位为同一市场"),
    ])+"\n\n"
        "新的是事件与候选抽样随机流；用户、原训练底座、隐藏模拟世界和好友划分沿用V1。A仍使用有训练反馈的好友划分，B仍使用原留出好友划分。"
        "它不构成新用户、独立世界或真实平台实验，也没有增加独立训练种子。没有按结果替换种子或重新选取较好的运行。\n\n"
        "同一新事件池还运行原TabM8，命名为 `original_tabm8`，使用原策略；这才是估计本次修复影响的配对参照。旧V1表与新guard表采用不同事件池，不能直接相减作为修复效应。\n\n"+source_note(protocol_path))
    required=['results/constant_guard/main_comparison.csv','results/constant_guard/paired_contrasts.csv','results/constant_guard/prediction_metrics.csv']
    if not all((root/p).is_file() for p in required):
        add("### 14.3 新事件实测结果\n\nNOT VERIFIED：当前报告生成时尚未取得完整的补充研究结果表。本节不预填成绩，也不根据输入探针推算修复后的系统收益。")
    else:
        sources.update(required)
        main=read_csv(root/required[0]);contrasts=read_csv(root/required[1]);errors=read_csv(root/required[2])
        primary=row_where(main,family='coordination',regime='B',method='tabm8')
        same_pool=row_where(contrasts,family='coordination',regime='B',baseline='original_tabm8')
        symmetric=row_where(contrasts,family='coordination',regime='B',baseline='symmetric_mlp')
        hgb=row_where(contrasts,family='coordination',regime='B',baseline='hgb')
        count=sum({(r['family'],r['regime']):int(r['markets']) for r in main}.values())
        add("### 14.3 新事件主场景模型结果\n\n"
            f"补充研究结果表覆盖 {integer(count)} 个机制-市场情境。预定主场景coordination/B中，guard TabM8的模拟期望净效用为 {fmt(primary['expected_net_per_user'])}/用户机会。"
            f"相对同池原TabM8，差值为 {fmt(same_pool['difference'])}（{percent(same_pool['relative_percent'])}），配对95%区间为 [{fmt(same_pool['ci_low'])}, {fmt(same_pool['ci_high'])}]。"
            f"相对同样guard的对称MLP变化 {percent(symmetric['relative_percent'])}；相对HGB变化 {percent(hgb['relative_percent'])}。"
            "这些是事后启动、固定修复规则下的条件结果，不恢复原V1作为无缺陷架构对照的地位。\n\n"+source_note(*required))
        if float(hgb['ci_low']) <= 0 <= float(hgb['ci_high']):
            add(f"相对HGB的配对95%区间为 [{fmt(hgb['ci_low'])}, {fmt(hgb['ci_high'])}]，跨过零；本次结果不能支持guard TabM8稳定超过HGB。")
        model_rows=[]
        for name in [*protocol['models']['coordination']['models'],'original_tabm8']:
            r=row_where(main,family='coordination',regime='B',method=name)
            candidates=[r for r in errors if r['family']=='coordination' and r['regime']=='B' and r['model']==name]
            er=candidates[0] if len(candidates)==1 else {}
            model_rows.append((MODEL_ZH.get(name,name),fmt(er.get('rmse')),fmt(er.get('mae')),fmt(r['expected_net_per_user']),integer(r['users'])))
        add(table(['guard模型/同池参照','新事件RMSE','新事件MAE','期望净效用/用户','用户机会'],model_rows)+"\n\n"
            "除明确标为原TabM8的同池参照外，本表神经模型均采用相同训练期恒定方向规则；HGB本身未使用该方向，其文件保持逐字节相同。仍沿用V1选定检查点和策略，未按新事件结果重新选模型。")
        grouped_path='results/constant_guard/prediction_error_groups.csv'
        if (root/grouped_path).is_file():
            sources.add(grouped_path);grouped=read_csv(root/grouped_path);group_rows=[]
            for name in ['tabm8','original_tabm8','tabm1_width48','symmetric_mlp_width48']:
                for group,label in [('multiplayer_active','多人标记=1有效候选'),('nonmultiplayer_active','非多人个人候选')]:
                    r=row_where(grouped,family='coordination',regime='B',model=name,group=group)
                    group_rows.append((MODEL_ZH.get(name,name),label,integer(r['rows']),fmt(r['rmse']),fmt(r['mae']),fmt(r['bias'])))
            add("主场景按多人标记分组的预测误差如下，用于判断已知异常在新事件中的表现。\n\n"+
                table(['模型/同池参照','候选子集','行数','RMSE','MAE','平均有符号误差'],group_rows)+"\n\n"
                "多人标记为1的组同时可能包含个人和联合动作，不等于真实共同参与；非多人组是本次训练未覆盖的个人游戏候选。屏蔽降低特定误差不代表这些游戏已经获得新的反馈训练。\n\n"+
                source_note(grouped_path))
        rows=[]
        for r in contrasts:
            if r['family']=='coordination' and r['regime']=='B':
                rows.append((MODEL_ZH.get(r['baseline'],r['baseline']),fmt(r['difference']),percent(r['relative_percent']),f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]"))
        add("主场景的全部配对比较如下。\n\n"+table(['guard TabM8相对参照','净效用绝对差','相对变化','配对市场95%区间'],rows)+"\n\n"
            "区间条件于同一世界与固定训练模型；市场用户可以重叠，不能解释为独立用户总体置信区间，也不能用它代替多次训练初始化。")
        fixed=[]
        for name in ['symmetric_mlp_width48','tabm1_width48','tabm4','tabm8','tabm16']:
            r=row_where(main,family='coordination',regime='B',method=name)
            er=row_where(errors,family='coordination',regime='B',model=name)
            spec=protocol['models']['coordination']['models'][name]['training_spec']
            fixed.append((MODEL_ZH[name],spec['width'],spec['lr'],fmt(er['rmse']),fmt(r['expected_net_per_user'])))
        add("### 14.4 相同宽度与学习率的修复后分支对照\n\n"+table(['guard模型','宽度','原训练学习率','新事件RMSE','期望净效用/用户'],fixed)+"\n\n"
            "这些模型均来自V1已训练检查点的相同屏蔽操作，没有追加拟合，也没有根据新事件更换主分支数。K=16在当前新事件上的净效用点估计较高，主报告仍保留原先冻结的K=8。恒定方向干扰被移除，但仍只有原固定初始化、有限训练预算和未补足的候选训练覆盖，不能把这一张表当成跨数据、跨种子的普遍分支规律。")
        family_rows=[]
        for family in protocol['family_order']:
            for regime in ['A','B']:
                values={m:row_where(main,family=family,regime=regime,method=m) for m in ['tabm8','symmetric_mlp','hgb','independent_ensemble','original_tabm8']}
                change=row_where(contrasts,family=family,regime=regime,baseline='original_tabm8')
                family_rows.append((FAMILY_ZH[family],regime,*[fmt(values[m]['expected_net_per_user']) for m in ['tabm8','symmetric_mlp','hgb','independent_ensemble','original_tabm8']],fmt(change['difference'])))
        add("### 14.5 全部机制A/B与同池原模型比较\n\n"+table(['机制','划分','guard TabM8','guard对称MLP','HGB','guard独立集成','同池原TabM8','修复绝对差'],family_rows)+"\n\n"
            "所有机制均保留，不使用其中最好的条件替换coordination/B主比较。不同机制的正负结果只能按本次同池对照解释；修复不等于完善训练覆盖，也不意味着所有模型或动作都会同幅度受益。\n\n"+source_note(*required))
    independent_path='audit/constant_guard_verification.json'
    independent=read_json(root/independent_path,optional=True)
    if independent is None:
        add("### 14.6 修复研究的独立核验\n\nNOT VERIFIED：当前报告生成时尚无独立guard核验总记录。应用阶段的结构PASS不替代新事件汇总、分配和检查点独立复算。")
    else:
        sources.add(independent_path)
        results=independent.get('results',{})
        projection=results.get('projection',{});markets=results.get('markets',{});replay=results.get('checkpoint_replay',{})
        counts=markets.get('counts',{})
        add("### 14.6 修复研究的独立核验\n\n"+table(['检查项目','判定','实际范围/数值'],[
            ('guard独立核验总记录',status(independent),'见原JSON'),
            ('原冻结文件完整性：前/后',f"{status(results.get('integrity_before'))} / {status(results.get('integrity_after'))}",'分别检查'),
            ('权重投影及前向保持',status(projection),f"{integer(projection.get('evaluation_identifiers'))}个评价标识；跨模型累计{integer(projection.get('forward_identity_rows_checked'))}行前向"),
            ('前向分支最大差','数值',fmt(projection.get('maximum_member_difference'),9)),
            ('新事件市场核验',status(markets),f"{integer(counts.get('markets'))}市场；{integer(counts.get('candidates'))}候选"),
            ('效用/预测误差汇总复算','数量',f"{integer(markets.get('aggregate_method_rows'))} / {integer(markets.get('aggregate_prediction_rows'))}"),
            ('分组误差复算','数量',integer(markets.get('grouped_error_rows'))),
            ('配对区间复算','数量',integer(markets.get('paired_bootstrap_intervals_recomputed'))),
            ('同池原TabM8区间复算','数量',integer(markets.get('paired_original_tabm8_intervals'))),
            ('检查点回放',status(replay),f"{integer(replay.get('checkpoint_identities'))}标识；{integer(replay.get('candidate_prediction_rows'))}行"),
            ('检查点回放最大差','数值',fmt(replay.get('max_abs_error'),9)),
        ])+"\n\n"
            "独立核验分别检查原文件未变、投影范围、训练与逐行验证前向、新事件候选和分配、效用/预测误差及配对区间。前向行数是多个模型累计核对的数量，不是唯一训练样本数量。通过这些检查仍不等于补齐训练支持、获得多种子证据或验证真实玩家体验。\n\n"+
            source_note(independent_path,'scripts/verify_constant_guard.py'))
        resolution_path='audit/guard_verifier_repair_resolution.json'
        resolution=read_json(root/resolution_path,optional=True)
        if resolution:
            sources.add(resolution_path)
            add("首次独立guard验证曾在空分组比率的CSV读取上遇到类型错误，失败日志和当时的验证器源码快照均保留。修正只把已知非空的数值字段显式转换为float，没有更改模型、结果、模拟器或策略。"
                f"局部读取复核之后，在全新目录实际完整重跑 {integer(resolution.get('full_reruns_after_local_repair'))} 次；最终记录为 {resolution.get('full_rerun_status','未记录')}。"
                "本报告保留初次失败与后续成功的完整链路，不把局部检查替代整套核验。\n\n"+
                source_note(resolution_path,resolution['initial_failure'],resolution['initial_script'],resolution['full_rerun']))
    performance_path='results/constant_guard_performance/inference_benchmark.json'
    performance=read_json(root/performance_path,optional=True)
    if performance is None:
        add("## 15. 修复检查点的独立性能实测\n\nNOT VERIFIED：当前报告生成时尚无guard检查点的完整性能记录。第9节来自V1检查点，不能替代本节，也不从参数形状相同推断相同耗时。")
    else:
        sources.add(performance_path)
        verification='audit/constant_guard_performance_verification.json'
        if (root/verification).is_file():sources.add(verification)
        add("## 15. 修复检查点的独立性能实测\n\n"
            f"本节单独计时的检查点为 `{performance['checkpoint']}`，SHA256为 `{performance['checkpoint_sha256']}`。"
            f"保持每条件 {performance['repeats']} 次、{performance['threads']} 个CPU线程，规模1万/10万/100万、批大小1024/8192，另测24个验证市场。"
            "三条路径各在新子进程中执行，评分包括特征展开或实体投影读取以及完整网络；完整推荐另包含候选生成与同一贪心分配。"
            "这是一次独立基准运行，保留全部单次记录，没有在多次运行中选择最快结果。它衡量修复后实现的效率，不是修复质量的新测试。\n\n"
            "评分源仍为原保存的逐行预测验证候选，并按整行有放回抽样；上下文不改写。该源没有覆盖非多人个人候选，完整24市场流程才包含这种候选。"
            "同口径使V1和guard可作工程参考，但不同时间的机器噪声仍可能影响跨运行差值；主要加速比均在各自运行内用相同检查点比较。\n\n"+source_note(performance_path,verification,'scripts/benchmark_inference.py'))
        scoring=[]
        for r in performance['scoring']:
            cache=r.get('hot_initial_cache') or r.get('final_cache') or {}
            scoring.append((integer(r['candidate_count']),r['batch_size'],MODE_ZH[r['mode']],fmt(r['median_seconds'],3),fmt(r['rows_per_second'],0),fmt(r['speedup_vs_ordinary'],3),fmt(r['peak_rss_mib'],1),fmt(cache.get('projected_cache_bytes',0)/1024**2,1)))
        add("### 15.1 修复检查点评分：全部规模、批大小与路径\n\n"+table(['候选数','批大小','路径','中位秒','候选/秒','加速比','峰值MiB','缓存MiB'],scoring)+"\n\n"
            "普通路径包含完整拼接，冷缓存包含实体投影构建，热缓存在计时前完成构建；共同模型与文件加载均排除。峰值RSS包含解释器、模型、表、候选、输出及缓存，不是纯缓存占用。")
        cache_rows=[]
        for r in performance['scoring']:
            if r['mode']=='cold_factorized':
                times=sorted(r['cold_cache_build_seconds'])
                cache_rows.append((integer(r['candidate_count']),r['batch_size'],fmt(times[len(times)//2],4),fmt(min(times),4),fmt(max(times),4)))
        add("修复检查点的冷缓存构建成本如下，已经包含在上表冷路径总耗时中。\n\n"+table(['候选数','批大小','构建中位秒','最小秒','最大秒'],cache_rows))
        recommendation=[]
        for r in performance['recommendation']:
            recommendation.append((r['batch_size'],MODE_ZH[r['mode']],r['market_count'],fmt(r['median_batch_seconds'],3),fmt(r['mean_market_seconds']*1000,2),fmt(r['p95_market_seconds']*1000,2),fmt(r['speedup_vs_ordinary'],3),fmt(r['peak_rss_mib'],1)))
        add("### 15.2 修复检查点完整推荐流程\n\n"+table(['批大小','路径','市场数/轮','全批中位秒','平均毫秒/市场','P95毫秒','加速比','峰值MiB'],recommendation)+"\n\n"
            "冷模式每轮24市场起点清空缓存，只在首市场建立一次并供后续市场复用；热模式在计时前建立。加速比是三轮全批总耗时中位数之比，逐市场均值是全部重复的均值，两者不能混算。")
        hot_complete=[r for r in performance['recommendation'] if r['mode']=='hot_factorized']
        if hot_complete and all(r['speedup_vs_ordinary']<1 for r in hot_complete):
            add("**本次guard完整推荐流程在两种批大小下均未取得加速。** 热缓存相对普通路径的倍率分别为 "+
                "、".join(f"批大小{r['batch_size']}：{r['speedup_vs_ordinary']:.3f}倍" for r in hot_complete)+
                "，全部低于1。百万候选评分阶段的较快结果不能替代完整推荐延迟；原V1完整流程的正向倍率也不能沿用于guard检查点。")
        maximum=max(r['max_absolute_error'] for r in performance['numerical_correctness'])
        add(f"本节普通/因子化最大绝对预测差为 {maximum:.9g}，全部绝对误差阈值检查为 {performance['all_absolute_error_checks_pass']}；"
            f"候选池一致为 {performance['all_candidate_pools_equal']}，最终动作一致为 {performance['all_decisions_equal']}。"
            "数值正确性与延迟结果分别解释，较慢或低于1倍的单元同样保留；没有GPU计时。\n\n"+source_note(performance_path,verification))
        v1=read_json(root/'results/performance/inference_benchmark.json')
        comparisons=[]
        for record in performance['scoring']:
            if record['mode']=='hot_factorized':
                original=next(r for r in v1['scoring'] if r['mode']=='hot_factorized' and r['candidate_count']==record['candidate_count'] and r['batch_size']==record['batch_size'])
                comparisons.append(('完整评分',integer(record['candidate_count']),record['batch_size'],fmt(original['speedup_vs_ordinary'],3),fmt(record['speedup_vs_ordinary'],3)))
        for record in performance['recommendation']:
            if record['mode']=='hot_factorized':
                original=next(r for r in v1['recommendation'] if r['mode']=='hot_factorized' and r['batch_size']==record['batch_size'])
                comparisons.append(('完整推荐',f"{record['market_count']}市场",record['batch_size'],fmt(original['speedup_vs_ordinary'],3),fmt(record['speedup_vs_ordinary'],3)))
        add("### 15.3 与原V1热缓存加速比并列\n\n"+table(['计时范围','规模','批大小','V1运行内倍率','guard运行内倍率'],comparisons)+"\n\n"
            "两列分别使用各自运行内普通路径作为分母，不是guard相对V1的耗时比。当前只做一次guard完整基准；运行之间的负载和计时波动并未通过多批交错试验控制，所以不能把两列的变化归因于置零操作本身。"
            "是否保留工程加速，应以本节全部实测单元和完整流程共同判断，不能只挑倍率最高的规模。")
        for extra in ['audit/constant_guard_performance_plan.json','audit/constant_guard_performance_execution.json']:
            if (root/extra).is_file():sources.add(extra)
    for extra in ['scripts/constant_feature_guard.py','scripts/run_guarded_holdout.py','scripts/verify_constant_guard.py','tests/test_constant_guard.py']:
        if (root/extra).is_file():sources.add(extra)
    for extra in ['audit/constant_guard_evaluation.json','audit/constant_guard_replay.json']:
        if (root/extra).is_file():sources.add(extra)
    return sections,sources


def build(root: Path):
    required = ["configs/cpu_rebuild.json", "audit/data_restore.json", "audit/history_independent_summary.json",
                "audit/backbone_selection_frozen.json", "audit/all_models_frozen_before_test.json",
                "audit/selection_coordination.json", "audit/simulation_visibility.json",
                "results/backbone_metrics.csv", "results/main_comparison.csv", "results/paired_contrasts.csv",
                "results/prediction_metrics.csv", "results/all_training_trials.json",
                "results/performance/inference_benchmark.json"]
    missing = [p for p in required if not (root / p).is_file()]
    if missing:
        raise FileNotFoundError("Reports are not generated before required results exist: " + ", ".join(missing))
    config = read_json(root / required[0]); data = read_json(root / "audit/data_restore.json")
    history = read_json(root / "audit/history_independent_summary.json")
    backbone = read_json(root / "audit/backbone_selection_frozen.json")
    frozen = read_json(root / "audit/all_models_frozen_before_test.json")
    visibility = read_json(root / "audit/simulation_visibility.json")
    environment = read_json(root / "audit/environment.json", optional=True) or {}
    main = read_csv(root / "results/main_comparison.csv"); contrasts = read_csv(root / "results/paired_contrasts.csv")
    errors = read_csv(root / "results/prediction_metrics.csv"); personal = read_csv(root / "results/backbone_metrics.csv")
    trials = read_json(root / "results/all_training_trials.json")
    performance = read_json(root / "results/performance/inference_benchmark.json")
    diagnostic = read_json(root / "audit/distribution_shift_diagnostic.json",optional=True)
    has_confirmed_defect = bool(diagnostic and diagnostic.get('status') == 'CONFIRMED')
    selections = {f: read_json(root / "audit" / f"selection_{f}.json") for f in config["families"]}
    chosen = selections["coordination"]["selected_tabm"]
    primary = row_where(contrasts, family="coordination", regime="B", baseline="symmetric_mlp")
    main_primary = row_where(main, family="coordination", regime="B", method=chosen)
    primary_hgb = row_where(contrasts,family="coordination",regime="B",baseline="hgb")
    primary_plain = row_where(contrasts,family="coordination",regime="B",baseline="plain_mlp")
    primary_independent = row_where(contrasts,family="coordination",regime="B",baseline="independent_ensemble")
    trained = [t for t in trials if t["status"] == "COMPLETE"]
    failed = [t for t in trials if t["status"] == "FAIL"]
    search = [t for t in trials if t["family"] == "coordination"]
    training_seconds = sum(number(t.get("training_seconds"), 0.0) for t in trained)
    fit_seconds = sum(number(t.get("fit_and_epoch_validation_seconds"), number(t.get("training_seconds"), 0.0)) for t in trained)
    test_groups = {(r["family"], r["regime"]): int(r["markets"]) for r in main}
    hot = [r for r in performance["scoring"] if r["mode"] == "hot_factorized"]
    e2e_hot = [r for r in performance["recommendation"] if r["mode"] == "hot_factorized"]
    max_error = max(c["max_absolute_error"] for c in performance["numerical_correctness"])
    generated = "2026-11-04（Asia/Hong_Kong，客户端任务日期）"
    counts = data["counts"]; s = config["simulation"]; j = config["joint"]; market = config["market"]
    pieces = []
    add = pieces.append
    add("# 《一起玩什么》CPU重建技术报告\n\n## 面向游戏社交属性的游戏-玩伴联合推荐\n\n"
        f"版本：{config['version']}。报告任务日期：{generated}。\n\n"
        "本报告由当前源代码、配置、保存预测和独立核验记录生成。真实好友及拥有数据、合成的共同活动反馈、历史保存结果和本次新运行结果在下文分别说明。")
    if has_confirmed_defect:
        add("**版本说明：以下主表保留原冻结V1运行。事后诊断已确认训练与逐行预测验证没有覆盖非多人个人游戏，且训练恒定列在这类市场候选上被标准化为异常输入。原始模型、预测和数值均保留，但V1收益及分支消融不能作为纯TabM优势的因果证据。** 缺陷、输入探针与修复边界见第6.6节；任何后续修复都必须另列版本与新评价记录，不能覆盖原始成绩。\n\n"+
            source_note('audit/distribution_shift_diagnostic.json'))
    guard_main_path='results/constant_guard/main_comparison.csv'
    guard_contrast_path='results/constant_guard/paired_contrasts.csv'
    if (root/guard_main_path).is_file() and (root/guard_contrast_path).is_file():
        guard_main=read_csv(root/guard_main_path);guard_contrasts=read_csv(root/guard_contrast_path)
        point=row_where(guard_main,family='coordination',regime='B',method='tabm8')
        original=row_where(guard_contrasts,family='coordination',regime='B',baseline='original_tabm8')
        symmetric=row_where(guard_contrasts,family='coordination',regime='B',baseline='symmetric_mlp')
        hgb_guard=row_where(guard_contrasts,family='coordination',regime='B',baseline='hgb')
        hgb_note='，但区间跨零，不能支持稳定超过HGB' if float(hgb_guard['ci_low'])<=0<=float(hgb_guard['ci_high']) else ''
        add(f"**另列的事后guard补充研究**保持原模型和策略，只屏蔽训练中严格恒定且归一化为零的输入方向；在新事件同池比较中，TabM8净效用为 {fmt(point['expected_net_per_user'])}/用户机会，相对原TabM8变化 {percent(original['relative_percent'])}，相对同样修复的对称MLP变化 {percent(symmetric['relative_percent'])}。"
            f"相对HGB点估计变化 {percent(hgb_guard['relative_percent'])}{hgb_note}。该研究在V1缺陷发现后实施，不替代V1，也不代表新用户或新模拟世界；完整结果与独立计时见第14、15节。\n\n"+
            source_note('audit/constant_guard_protocol.json',guard_main_path,guard_contrast_path))
    add("## 1. 本次回答了什么问题\n\n"
        "多人游戏推荐需要同时回答三个问题：玩什么、找哪位好友一起玩、用哪种推荐方式促成活动。单独判断两个人各自喜欢某款游戏，不能直接得到他们能否共同参与以及是否值得花费推荐资源。\n\n"
        "本项目以候选 `(u, v, g, a)` 为决策单位：u和v是真实好友，g是合法游戏，a是推荐动作。系统在多个好友和多个共同游戏中选择活动，并保留个人推荐与不推荐选项；在每轮曝光预算和参与者冲突约束下，联合分配有限推荐机会。\n\n"
        f"本次主分析在实验前固定为时间协调机制的B测试，即留出好友对上的新共同活动情境。验证阶段选中的参数高效集成分支为 **{MODEL_ZH.get(chosen,chosen)}**，"
        f"覆盖 {integer(main_primary['markets'])} 个测试市场、{integer(main_primary['users'])} 个用户机会。{evidence_conclusion(primary,has_confirmed_defect)}\n\n"
        f"同一主场景中，TabM相对普通MLP变化 {percent(primary_plain['relative_percent'])}，相对参数近似匹配独立集成变化 {percent(primary_independent['relative_percent'])}，相对完整特征HGB变化 {percent(primary_hgb['relative_percent'])}。强表格基线HGB仍应保留，不能将相对神经基线的增量概括为全面领先。\n\n"
        f"系统计算侧已比较普通与因子化推理，最大绝对预测差为 {max_error:.3g}；"
        f"已测热缓存评分加速比分布在 {min(r['speedup_vs_ordinary'] for r in hot):.3f} 至 {max(r['speedup_vs_ordinary'] for r in hot):.3f} 倍。"
        "这只是对应工作负载的评分阶段结果；包含候选生成和分配的完整延迟另表报告。任何负向结果与较慢配置均保留。\n\n" +
        source_note("audit/joint_protocol_before_training.json", "audit/selection_coordination.json", "results/paired_contrasts.csv", "results/performance/inference_benchmark.json"))
    add("## 2. 数据恢复与历史证据\n\n### 2.1 真实数据规模\n\n" + table(
        ["数据项", "历史目标", "本次重新计算", "数据含义"], [
            ("匿名用户", integer(data["historical_expected_counts"]["users"]), integer(counts["users"]), "密集好友条件队列"),
            ("合格无向好友对", integer(data["historical_expected_counts"]["eligible_friend_pairs"]), integer(counts["eligible_friend_pairs"]), "原始好友边经资格过滤"),
            ("用户-游戏拥有关系", integer(data["historical_expected_counts"]["user_game_ownerships"]), integer(counts["user_game_ownerships"]), "去重后的静态拥有记录"),
            ("好友-游戏候选关系", integer(data["historical_expected_counts"]["friend_game_candidates"]), integer(counts["friend_game_candidates"]), "双方拥有且有多人标签代理的候选"),
            ("游戏目录", integer(data["historical_expected_counts"]["catalog_games"]), integer(counts["catalog_games"]), "完整目录；不等于所有游戏均被该队列拥有"),
        ]) + "\n\n"
        f"全量来源核对实际扫描 {integer(data['source_reconciliation']['raw_interaction_rows_scanned'])} 条原始互动行和 "
        f"{integer(data['source_reconciliation']['raw_friend_rows_scanned'])} 条原始好友行；密集数据发布清单的 "
        f"{integer(data['dense_release_manifest_entries_verified'])} 个文件条目通过哈希核验。"
        f"数据审计执行 {integer(data['check_groups_executed'])} 组检查，失败 {integer(data['check_groups_failed'])} 组。"
        "重复游玩时长采用相同用户-游戏组内最大值，不能重复累加。\n\n"
        "这是一组特意保留较密好友关系的用户，不能视为Steam总体的随机样本。共同拥有游戏、存在好友边、带多人标签，都不能证明真实共同游玩。数据中的活动情境、推荐反馈与满意度仍须依赖明确的模拟假设。\n\n" +
        source_note("audit/data_restore.json", "audit/data_restore_checks.jsonl.gz", "reports/ATTACHMENT_DATA_AUDIT_zh.md"))
    add("### 2.2 划分与可见信息\n\n" + table(["划分", "数量", "本次用途"], [
        ("positive_split=0", integer(counts["positive_split_counts"].get("0")), "已拥有但未作为正向游玩记录；候选资格与审计"),
        ("positive_split=1", integer(counts["positive_split_counts"].get("1")), "个人偏好训练图与训练期统计"),
        ("positive_split=2", integer(counts["positive_split_counts"].get("2")), "个人偏好验证"),
        ("positive_split=3", integer(counts["positive_split_counts"].get("3")), "个人偏好测试"),
        *[("好友对 " + name, integer(row["pairs"]), {"train":"共同活动训练及A情境", "validation":"独立验证反馈与策略选择", "test":"B留出好友对评价"}[name]) for name,row in data["friend_split_statistics"].items()],
    ]) + "\n\n"
        "个人正例划分和好友对划分是两个层次。A评价已见共同反馈好友对上的新情境；B评价没有训练共同反馈的真实好友对。B中的用户和好友边可以已被系统知道，因此不是新用户冷启动，也不是未知好友关系预测。当前数据是静态快照，不能写成对真实未来活动的时间外推。\n\n"
        "LightGCN仅使用positive_split=1传播；公开游戏属性、完整已拥有集合用于合法候选，训练期偏好统计只看训练正例。`positive_games_audit_only`不进入模型；近期时长异常字段保持原始值并通过有效性标记处理。\n\n" +
        source_note("src/togetherplay/data.py", "audit/feature_lineage.json", "audit/data_restore.json"))
    old = history["dense_saved_table_consistency"]["historical_coordination_B"]
    history_rows = [
        ("真实用户/好友/拥有数据", "有原始文件与映射", "全量来源及哈希核对", status(data), "可严格比较"),
        ("历史03个人推荐工程", "保存代码、权重、排名", "独立重算保存排名，另见检查点回放记录", status(history["historical_backbone"]), "历史队列与本次密集队列不同"),
        ("历史04早期联合工程", "保存代码、模型和决策", "独立复算旧模拟玩伴结果", status(history["historical_early"]), "旧玩伴不是本次真实好友"),
        ("历史密集联合系统", fmt(old["selected_system"]), fmt(row_where(main,family="coordination",regime="B",method="symmetric_mlp")["expected_net_per_user"]), "仅方法重建；不计算数值差", "旧源代码、模拟器和权重缺失"),
        ("历史前沿探索", "对话中约+2.87%、+1.55%", "本次重新实现，未使用旧数值验收", "NOT VERIFIED", "原前沿工程未恢复"),
    ]
    add("### 2.3 能复现到哪一层\n\n" + table(["对象", "历史记录", "本次工作/值", "判定范围", "可比性"], history_rows) + "\n\n"
        "历史密集单种子记录中，对称token MLP的0.14538576、个人动作0.13264481等数值可以从保存汇总表复算，但缺少原始逐候选预测、原模拟器和检查点，不能严格回放其决策。"
        "本次对称拼接MLP只复现成员交换不变这一性质，不冒充原token网络。新模拟器的生成规律、训练预算与特征有明确差异，因此不能把新旧净效用数值相减作为方法提升。\n\n" +
        source_note("audit/history_independent_summary.json", "audit/history_inventory.json", "reports/HISTORICAL_REPRODUCTION_zh.md"))
    add("## 3. 完整技术链路与研究依据\n\n"
        "真实Steam数据形成用户-游戏稀疏图和真实好友候选；LightGCN学习个人表示；候选生成器枚举合法游戏-玩伴-动作；联合模型预测动作净效用；因子化推理减少重复特征投影；最后用贪心或MILP满足曝光预算和参与者冲突约束。\n\n" +
        table(["模块", "解决的问题", "本次技术", "明确边界"], [
            ("数据与候选", "多好友、多游戏构成大量重复关系", "CSR稀疏矩阵、真实好友索引、分块计算", "单机CPU；未使用Spark/Hadoop分布式执行"),
            ("个人兴趣", "从训练正例得到用户与游戏表示", "两层LightGCN；Popularity和SVD对照", "训练图与留出正例隔离"),
            ("联合价值", "个体兴趣不足以代表共同活动收益", "普通/对称MLP、TabM式集成、独立集成、HGB", "监督是合成执行反馈"),
            ("计算复用", "连接后同一实体被反复拼接和投影", "实体首层投影缓存", "专用因子化；不是完整InferF"),
            ("分配", "预算有限且玩家不能同时参与冲突活动", "贪心与MILP", "最优性仅针对给定候选、分数和约束"),
        ]) + "\n\n"
        "LightGCN的来源是SIGIR 2020工作，保留邻域线性传播和层表示组合。[R1] TabM为ICLR 2025工作，在MLP和BatchEnsemble基础上研究参数高效集成。[R2][R3] InferF的预印本发表于2025年，标题和作者列于SIGMOD 2026官方录用名单，研究连接后模型计算的因子化下推。[R4][R5]\n\n"
        "本项目的新颖性来自共同活动决策任务与近期评分/计算机制的结合及验证，不是首次提出LightGCN、BatchEnsemble、TabM或因子化计算。"
        "关系上下文网络、流匹配和大模型生成推荐没有被本轮实现，报告不沿用旧对话中未恢复的探索结果。")
    add("## 4. 个人偏好底座：真实LightGCN训练\n\n"
        f"用户与游戏向量维度为 {config['backbone']['dim']}，传播层数为2。先把训练交互转换为用户-游戏二部图，使用对称度归一化；最终向量为初始向量和两层传播结果的等权平均。BPR比较训练正例与负例的内积差，并加入嵌入正则。\n\n"
        f"**本次“轮”是一次BPR参数更新，而不是完整遍历全部训练边的epoch。** 每轮从训练边中有放回采样 {integer(config['backbone']['samples_per_epoch'])} 个正例，配负例后执行一次稀疏传播、反向传播及优化器更新。"
        f"每个学习率最多 {config['backbone']['epochs']} 轮，学习率候选为 {config['backbone']['learning_rates']}；每 {config['backbone']['eval_every']} 轮进行验证。"
        f"选中学习率 {backbone['selected']['lr']}、第 {backbone['selected']['selected_epoch']} 次更新的检查点。\n\n"
        "验证选型先在固定抽取的至多768个用户上按NDCG@20进行，随后报告全部合格用户的验证和测试指标。候选限于已知拥有集合：验证排除训练正例，测试排除训练和验证正例。测试候选更少，不能把验证到测试的指标上升当成时间上的性能进步。\n\n" +
        table(["方法", "划分", "Recall@20", "NDCG@20", "评价用户"], [
            (r["model"], "验证" if str(r["split"]) == "2" else "测试", fmt(r["recall20"]), fmt(r["ndcg20"]), integer(r["users"])) for r in personal
        ]) + "\n\n" + source_note("src/togetherplay/backbone.py", "audit/backbone_selection_frozen.json", "results/backbone_metrics.csv"))
    lgn = row_where(personal,model="LightGCN",split="3")
    competitors = [r for r in personal if str(r["split"]) == "3" and r["model"] != "LightGCN"]
    stronger = [r for r in competitors if float(r["ndcg20"]) > float(lgn["ndcg20"])]
    if stronger:
        add("### 4.1 保留负向结果\n\n"
            f"在本轮有限更新预算和已拥有集合排序任务上，LightGCN测试NDCG@20为 {fmt(lgn['ndcg20'])}，低于 " +
            "、".join(f"{r['model']}（{fmt(r['ndcg20'])}）" for r in stronger) + "。不能据此宣传LightGCN在当前数据上优于简单协同方法。\n\n"
            "源码还显示负样本来自未拥有游戏，而评估发生在已拥有库内，两者目标不完全一致；有限更新次数、密集队列结构和这个目标差异都可能影响结果。这里仅提出可能解释，没有额外控制实验支持哪一项是主要原因。后续可单独比较库内负采样或更充分训练，但不能在本次测试后改口径并替换已冻结成绩。")
    add("## 5. 独立模拟世界、动作与反馈\n\n### 5.1 哪些输入真实，哪些是模拟\n\n" +
        table(["类型", "字段及来源", "能否作为模型输入"], [
            ("真实记录", "好友、拥有记录、训练期游玩统计、公开游戏属性", "可以；严格遵守划分"),
            ("真实记录的派生表示", "训练LightGCN向量、训练期类型偏好、训练热度", "可以；没有验证/测试游玩时长"),
            ("合成可观察变量", "带噪角色/技能/节奏/社交代理、游戏需求代理、可用性、场景及双人资格", "可以；明确不是Steam实测字段"),
            ("模拟隐藏状态", "无噪偏好、角色/技能/节奏、好友信任、真实难度及同步摩擦", "禁止直接输入模型"),
            ("标签与审计真值", "动作期望效用、执行效用、参与状态、反馈", "只用于监督或评估，不作为特征"),
        ]) + "\n\n"
        f"当前用户特征为 {visibility['user_dim']} 维，游戏特征为 {visibility['game_dim']} 维，动作编码6维、情境9维；完整拼接输入为 "
        f"{2*visibility['user_dim']+visibility['game_dim']+6+9} 维。合成问卷类观测由隐藏属性加噪产生，噪声标准差为 {s['measurement_noise']}；它使模型可以学习不完全可见的交互条件，却不能替代未来真实用户采集。\n\n"
        "模拟器的隐藏属性由训练期类型画像、公开属性及固定随机扰动构造，独立于待测模型的评分。更换MLP、TabM或HGB不会改写效用真值。所有方法面对同一批合成反馈、候选与预算。\n\n" +
        source_note("src/togetherplay/simulator.py", "audit/simulation_visibility.json", "audit/feature_lineage.json"))
    add("### 5.2 六类动作与资源核算\n\n" + table(["编号/动作", "曝光", "占用玩家", "模拟机制", "确定性成本"], [
        ("0 不推荐",0,0,"保留机会、不发起活动", "0"),
        ("1 个人推荐",1,1,"只向u推荐可单独游玩的游戏",fmt(s['exposure_cost'],3)),
        ("2 u邀请v",1,2,"u直接接收推荐，v通过邀请接触",fmt(s['exposure_cost']+s['invitation_cost'],3)),
        ("3 v邀请u",1,2,"与上一动作交换发起者",fmt(s['exposure_cost']+s['invitation_cost'],3)),
        ("4 双侧独立",2,2,"两人可分别参与，不触发同步共同状态",fmt(2*s['exposure_cost'],3)),
        ("5 双侧关联",2,2,"在模型假设下改善双方同步参与概率",fmt(2*s['exposure_cost']+s['linked_cost'],3)),
    ]) + "\n\n"
        "单侧邀请虽然只消耗一次平台曝光，却占用两名潜在参与者，另收邀请成本。双侧动作消耗两次曝光。个人动作在编码中令u=v，但分配只计算一个用户。任何可以单独游玩的共同候选游戏，都会补齐双方同游戏个人动作，避免联合方法看到额外游戏而制造不公平收益。\n\n"
        f"每个局部市场至多 {market['users']} 名用户，曝光预算为市场用户数乘 {market['budget_fraction']} 后向下取整。候选好友来自对应划分内真实好友图的邻域，最多抽取每条边 {market['games_per_edge']} 款共同游戏，并加入个人游戏候选。"
        "同一轮每名玩家最多被分配到一个冲突活动。净效用的统一定义为：实际参与者体验减各自外部选项，再减动作成本；没有推荐的增量净效用为零。\n\n" + source_note("src/togetherplay/simulator.py", "src/togetherplay/allocation.py", "configs/cpu_rebuild.json"))
    add("### 5.3 五个互斥参与状态\n\n" + table(["状态", "含义", "效用组成", "未参与体验"], [
        (0,"双方未参与","仅动作成本","双方均缺失"),
        (1,"仅u参与","u个人体验减外部选项，再减动作成本","v缺失"),
        (2,"仅v参与","v个人体验减外部选项，再减动作成本","u缺失"),
        (3,"双方参与但各自游戏","两份个人体验，各减一次外部选项，再减成本","均有参与体验"),
        (4,"双方共同游戏","两份共同体验，各减一次外部选项，再减成本","均有参与体验"),
    ]) + "\n\n"
        "先采样带相关性的双方响应，再按可用性决定参与，最后按同步概率决定共同游戏。需要两人的合成游戏资格会取消不满足共同状态的参与。状态概率逐行非负且归一化。"
        f"参与后的体验服从以机制均值为中心的Beta分布，集中参数为 {s['beta_concentration']}；外部选项为每名参与者 {s['outside_option']}。\n\n"
        f"参与者以概率 {s['feedback_rate']} 提供反馈；未参与者体验保存为缺失，而不是零。仅当所有实际参与者反馈完整时才生成训练标签，并用反馈完整概率的倒数加权，"
        "避免把缺反馈样本直接填零。标签是一次随机执行得到的净效用；验证和测试同时可以读取模拟器解析期望，但该真值只做选型和评价。期望净效用与单次执行净效用分别报告，不能混写成现实满意度。\n\n" +
        source_note("src/togetherplay/simulator.py", "audit/protocol_tests.json", "data/simulation/coordination/training.npz"))
    mechanisms = [
        ("null","不增加额外共同体验均值；仍保留动作、参与和资格机制"),
        ("fixed","好友信任与社交性产生固定陪伴收益"),
        ("similarity","节奏差异和游戏同步需求影响共同体验"),
        ("complement","两人角色覆盖相对游戏需求影响收益"),
        ("skill","平均技能与游戏难度、竞技技能差异影响收益"),
        ("coordination","时间同步摩擦较强，关联活动作用于同步概率"),
        ("conflict","角色覆盖、节奏差与技能差造成非对称个人体验"),
        ("threshold","两人组合能力是否跨过游戏需求门槛"),
    ]
    add("### 5.4 八种机制及严格负控制\n\n" + table(["机制", "中文", "本次定义"], [(k,FAMILY_ZH[k],desc) for k,desc in mechanisms]) + "\n\n"
        "这些机制是可检验的模拟假设，没有被现有Steam满意度数据证实。`null`没有额外共同体验均值，但仍保留参与和资源机制，因此不能代替严格加性软件负控制。"
        "后者另外规定双侧价值恰好等于两份个人价值、资源成本相等、候选完整，再比较MILP最优目标，检查联合动作是否凭空创造收益。\n\n" +
        source_note("src/togetherplay/simulator.py", "audit/strict_additive_control.json"))
    add("## 6. 联合评分器与公平对照\n\n"
        "普通MLP直接处理拼接表格特征。对称MLP对原始特征交换玩家角色、同时交换邀请方向和双方情境，再平均两种表示的预测。对称性要求同一活动换一种输入顺序后总价值一致，不要求两名玩家个人体验相等。\n\n"
        "TabM式模型每层只有一份共享矩阵W，同时为每个分支保留输入缩放r、输出缩放s、偏置以及独立输出头。第一层通过不同输入调制产生分支差异，其余层采用较保守初始化；各分支都直接接受监督，训练损失是每个分支MSE的均值，推理时才平均输出。[R2][R3]\n\n"
        "```text\nh_k = ReLU((W @ (r_k * h)) * s_k + b_k)\nloss = mean_over_samples_and_branches((prediction_k - label)^2)\nscore(x) = mean_k((q_k(x) + q_k(swap_raw_roles(x))) / 2)\n```\n\n"
        "多个完全独立MLP作为独立集成基线，按整数宽度尽量接近TabM的参数量；HGB使用同样的完整输入。K=1保留调制参数，是同一架构家族的单分支消融，而不是参数量完全相同的普通MLP。"
        "不同模型的参数量、计算量和训练耗时分别报告，不能把同输入等同于所有资源完全相同。\n\n" +
        table(["比较项", "实际设计"], [
            ("主机制模型", "普通MLP、对称MLP、TabM式K=1/4/8/16、独立MLP集成、HGB"),
            ("神经模型配置", f"两组预先配对：width/lr = {list(zip(j['widths'],j['learning_rates']))}；不是全部组合的笛卡尔积"),
            ("HGB配置", "两组预先配对：max_leaf_nodes/learning_rate = (15, 0.05)、(31, 0.1)；不使用神经宽度/学习率口径"),
            ("神经网络训练", f"depth={j['depth']}，dropout={j['dropout']}，每次均完整执行{j['epochs']}轮，batch={j['batch_size']}"),
            ("训练情境", f"每机制抽取{integer(j['training_contexts'])}个好友-游戏场景，展开动作并剔除不可独玩个人候选"),
            ("验证情境", f"每机制{integer(j['prediction_validation_contexts'])}个预测验证场景，另用{market['validation_markets']}个验证市场选择策略"),
            ("策略参数", "贪心alpha取0/1，双人保守扣分取0/0.03；只按验证市场期望净效用选择"),
            ("其他七机制", "沿用主机制验证选定配置，重训对称MLP、选定TabM分支、独立集成与HGB，不追加独立搜索"),
            ("正式主搜索", f"记录{len(search)}次预设配置试验；Optuna负责记录枚举，不是TPE自适应搜索"),
            ("全部拟合", f"完成{len(trained)}次，失败{len(failed)}次，剪枝{frozen.get('pruned','未记录')}次；额外拟合{len(trials)-len(search)}次"),
        ]) + "\n\n"
        "35次神经网络拟合均完成16轮训练，没有实际早停；再从逐轮检查点中选预测验证RMSE最低者。因此表中的选中轮不是训练停止轮。最终配置和贪心策略再按独立验证好友市场的净效用选择。所有机制的配置在测试前保存冻结记录。"
        "V1模拟器、候选规则、动作成本和主分析场景没有根据最终测试结果调整。这个选择时序事实不表示候选覆盖与预处理设计不存在缺陷；事后发现的具体问题在第6.6节另行说明。\n\n" + source_note("src/togetherplay/models.py", "src/togetherplay/experiment.py", "audit/all_models_frozen_before_test.json", "results/all_training_trials.json"))
    model_rows = []
    for name, record in selections["coordination"]["models"].items():
        er = row_where(errors,family="coordination",regime="B",model=name)
        point = row_where(main,family="coordination",regime="B",method=name)
        model_rows.append((MODEL_ZH.get(name,name), integer(record.get("parameters")), str(record["selected_epoch"]), fmt(record["training_seconds"],2),fmt(er["rmse"]),fmt(er["mae"]),fmt(point["expected_net_per_user"])))
    add("### 6.1 主场景模型对照\n\n" + table(["模型", "参数量", "选中轮", "训练秒", "测试RMSE", "测试MAE", "测试净效用/用户"], model_rows) + "\n\n"
        "HGB不使用神经网络参数量口径；其行中的160表示固定完成的boosting迭代数，且关闭early_stopping。神经模型的选中轮表示完整16轮训练后保留的最佳验证检查点，不是停止轮。神经网络训练秒数只计优化循环，不含每轮验证；HGB计fit阶段。完整试验日志还保存训练加逐轮验证的时间，但数据构造和验证分配另有成本。"
        "RMSE和MAE针对候选动作的解析期望净效用，推荐净效用则经过预算及冲突分配；两种指标衡量不同问题，不保证排序一致。\n\n" +
        source_note("audit/selection_coordination.json", "results/prediction_metrics.csv", "results/main_comparison.csv", "results/all_training_trials.json"))
    selected_error=row_where(errors,family='coordination',regime='B',model=chosen)
    baseline_error=row_where(errors,family='coordination',regime='B',model='symmetric_mlp')
    if float(selected_error['rmse'])>float(baseline_error['rmse']):
        add(f"本次选定TabM的测试RMSE为 {fmt(selected_error['rmse'])}，高于对称MLP的 {fmt(baseline_error['rmse'])}。虽然分配后的期望净效用更高，但不能写成候选预测精度也提高；验证策略价值、整体回归误差与最终选中动作并不等价。报告保留这种不一致，没有修改模型或测试结果来消除它。")
        if has_confirmed_defect:
            add("这一现象现有具体诊断证据：非多人个人候选在训练恒定特征上产生范围外输入，主导TabM8的总平方误差；不同初始化和分支数在该未训练方向上的偏差又会影响分配。不能仅以评价指标不同来解释或淡化这一实现缺陷。")
    test_k16=row_where(main,family='coordination',regime='B',method='tabm16')
    if chosen!='tabm16' and float(test_k16['expected_net_per_user'])>float(main_primary['expected_net_per_user']):
        add("K=16在本次主场景测试上的净效用点估计高于K=8，但实验继续保留验证阶段选中的主模型，不根据测试集改选分支数。")
    branch_trials = [r for r in trials if r['family']=='coordination' and r['model'].startswith('tabm') and r['status']=='COMPLETE']
    add("### 6.2 分支数量与配置消融\n\n" + table(["模型", "宽度", "学习率", "参数量", "验证RMSE", "验证策略净效用", "训练秒"], [
        (MODEL_ZH.get(r['model'],r['model']),r['training_spec']['width'],r['training_spec']['lr'],integer(r.get('parameters')),fmt(r['validation_rmse']),fmt(r['validation_policy']['value']),fmt(r['training_seconds'],2)) for r in branch_trials
    ]) + "\n\n"
        "这张表保留同一宽度/学习率配置下不同分支数的验证比较。主模型表包含各家族验证选定配置及两个预先冻结的宽48辅助控制；不同宽度配置之间的测试差值不能归因为分支数这一单一因素。"
        "也不能把分支预测差异直接称为经过校准的不确定性。\n\n" + source_note("results/all_training_trials.json", "audit/model_functional_tests.json"))
    fixed_names=['symmetric_mlp_width48','tabm1_width48','tabm4','tabm8','tabm16']
    if all(name in selections['coordination']['models'] for name in fixed_names):
        fixed_rows=[]
        for name in fixed_names:
            record=selections['coordination']['models'][name]
            if record['training_spec']['width']!=48 or abs(record['training_spec']['lr']-.001)>1e-12:
                raise ValueError('Fixed-width comparison is not actually width48/lr.001: '+name)
            point=row_where(main,family='coordination',regime='B',method=name)
            er=row_where(errors,family='coordination',regime='B',model=name)
            fixed_rows.append((MODEL_ZH.get(name,name),48,.001,integer(record.get('parameters')),fmt(er['rmse']),fmt(point['expected_net_per_user']),record['checkpoint']))
        add("### 6.3 测试前冻结的固定宽度对照\n\n"+table(['模型','宽度','学习率','参数量','测试RMSE','测试净效用','检查点'],fixed_rows)+"\n\n"
            "这组对照固定宽度48、学习率0.001，并保持相同数据、隐藏深度、dropout与训练预算。K=1及对称MLP的宽48配置使用已经训练的trial0检查点，作为两个额外评价标识在任何测试生成前冻结，未增加正式拟合次数，也未改变预先选定的主TabM。"
            "因此主机制有8类常规模型及2个辅助固定宽度评价对象。分支增加仍伴随调制参数增加；与近似参数匹配独立集成的结果应同时参考。"
            "测试前冻结避免了按测试结果选用这一对照，但无法消除后来查明的训练覆盖和恒定列混杂。因此即使宽度、学习率相同，也不能把本表的整市场差距解释成分支数的纯收益。\n\n"+source_note('audit/pre_test_fixed_width_ablation.json','audit/selection_coordination.json','results/main_comparison.csv','results/prediction_metrics.csv'))
    inference_timing = read_csv(root / 'results/model_inference_timing.csv',optional=True)
    if inference_timing:
        columns=[k for k in ['model','family','rows','batch_size','median_seconds','rows_per_second','peak_rss_mib'] if k in inference_timing[0]]
        if len(columns)<3:
            columns=list(inference_timing[0])[:7]
        labels={'model':'模型','family':'机制','rows':'候选行','batch_size':'批大小','median_seconds':'中位秒','rows_per_second':'候选/秒','peak_rss_mib':'峰值MiB'}
        display=[]
        for r in inference_timing:
            values=[]
            for key in columns:
                value=r.get(key,'')
                if key=='model':value=MODEL_ZH.get(value,value)
                elif key in ['rows','batch_size']:value=integer(value)
                elif key=='median_seconds':value=fmt(value,6)
                elif key in ['rows_per_second','peak_rss_mib']:value=fmt(value,1)
                values.append(value)
            display.append(values)
        add("### 6.4 模型间推理计时\n\n"+table([labels.get(k,k) for k in columns],display)+"\n\n模型计时覆盖8个主模型；两个辅助固定宽度评价对象未单独计时，不能为其补填推测值。\n\n"+source_note('results/model_inference_timing.csv'))
    else:
        add("### 6.4 模型间推理计时\n\n当前未取得同一工作负载下各联合模型的独立推理计时表，标记为NOT VERIFIED。下文对选定TabM的普通/因子化比较，不能替代MLP与TabM之间的效率比较。")
    diversity=read_json(root/'audit/branch_diversity.json',optional=True)
    if diversity:
        add("### 6.5 分支多样性检查\n\n"+table(['模型','分支数','平均分支标准差','最大分支范围'],[
            (MODEL_ZH.get(name,name),r['branches'],fmt(r['mean_member_std']),fmt(r['max_member_range'])) for name,r in diversity.items()
        ])+"\n\n这些数值只检查在同一输入上的分支输出是否完全重合；1分支标准差为零是定义结果。多分支存在差异不等于该差异有益，也不是经过校准的不确定性。分支机制的性能价值还需排除候选覆盖和预处理混杂。\n\n"+source_note('audit/branch_diversity.json'))
    if has_confirmed_defect:
        summary = diagnostic['primary_summary']
        normalization = diagnostic['normalization_recomputed']
        feature_index = diagnostic['feature_layout']['multiplayer_column']
        multiplayer_column = next(r for r in diagnostic['problem_columns'] if r['index'] == feature_index)
        coverage = diagnostic['validation_market_support']
        diagnostic_rows = []
        for key,label in [('tabm8_all','TabM8：全部有效候选'),('tabm8_multiplayer','TabM8：多人标记=1'),('tabm8_nonmp','TabM8：非多人个人候选'),('k1_width48_nonmp','K=1宽48：非多人个人候选')]:
            record=summary[key]
            diagnostic_rows.append((label,integer(record['n']),fmt(record['rmse']),fmt(record['bias']),fmt(record['prediction_mean']),fmt(record['truth_mean'])))
        add("### 6.6 事后确认的V1缺陷：训练覆盖与恒定特征外推\n\n"
            f"训练样本和逐行预测验证样本都由好友共有多人游戏生成，个人动作只是这些共同游戏的个人替代；主机制实际训练 {integer(normalization['training_rows'])} 行、逐行验证 {integer(normalization['validation_rows'])} 行。"
            "市场生成器另外加入合法已拥有游戏的个人候选，其中包含非多人游戏，因此两类输入分布不同。"
            f"需要区别的是：另用于策略选择的 {integer(coverage['markets'])} 个验证市场已经包含 {integer(coverage['nonmp_active_rows'])} 条非多人有效候选；缺口发生在反馈训练及逐行RMSE选轮数据，不能笼统写成所有验证都没有这种候选。\n\n"
            f"完整输入第 {feature_index} 列（从0计数）是game.multiplayer_tag_proxy。它在训练中恒为 {fmt(multiplayer_column['training_mean'],0)}，标准差为 {fmt(multiplayer_column['training_std'],0)}；"
            f"预处理仅将尺度下限夹为 {fmt(multiplayer_column['stored_scale'],2)}，没有屏蔽零方差方向。非多人候选原值0因此被映射为(0-1)/0.01=-100，训练时该坐标始终为0。"
            "这一未受训练约束的方向仍保留随机参数，普通MLP、对称MLP和不同集成结构可能在其上产生不同方向与幅度的外推。问题归类为训练覆盖、预处理及验证设计缺陷；现有证据不指向TabM前向公式、交换对称性或因子化数学等价性错误。\n\n"+
            table(['冻结模型/候选子集','候选行数','RMSE','平均有符号误差','预测均值','真值均值'],diagnostic_rows)+"\n\n"
            f"主场景B的非多人个人候选只占有效候选的 {100*summary['nonmp_active_fraction']:.2f}%，却贡献TabM8总平方误差的 {100*summary['tabm8_nonmp_sse_fraction']:.2f}%；"
            f"K=1宽48对应比例为 {100*summary['k1_width48_nonmp_sse_fraction']:.2f}%。两者在该子集的偏差方向相反，会影响哪些个人动作进入最终分配。"
            "所以原V1收益、K=1/4/8/16消融及与对称MLP的差异都受这一缺陷混杂，不能单独证明参数高效集成产生了所示改进。\n\n"+
            source_note('audit/distribution_shift_diagnostic.json','src/togetherplay/simulator.py','src/togetherplay/experiment.py','src/togetherplay/models.py'))
        probe_rows=[]
        for record in diagnostic['input_only_probes']:
            if record['regime']=='B' and record['model'] in ['tabm8','tabm1_width48']:
                probe_rows.append((MODEL_ZH[record['model']],integer(record['n']),fmt(record['original_nonmp']['rmse']),fmt(record['probe_nonmp']['rmse'])))
        add("保持权重、其余输入与原真值不变，仅把第132列改回训练常数1的输入探针如下。\n\n"+
            table(['冻结模型','非多人候选行数','原RMSE','单列中和探针RMSE'],probe_rows)+"\n\n"
            "探针支持该列异常是主要误差来源，但它是已经查看测试后进行的输入干预，不是新训练模型成绩，不替换原预测、不产生新的未见测试结论。"
            "不推荐动作的编码列也在训练中恒定，但最终预测显式设为0且预测误差只统计有效动作，因此不是当前有效候选RMSE异常的来源。\n\n"
            "后续若执行修复，必须保留V1并在看到新测试事件前写定修复规则、选择范围与随机流。训练期确定的零方差屏蔽可消除这个无训练信号方向，却不能自动补足非多人游戏内容和嵌入的训练覆盖；修复范围与剩余缺口应分别报告。"
            "同一模拟世界中的新事件留出也不能宣称为新的真实用户或独立平台泛化证据。\n\n"+
            source_note('audit/distribution_shift_diagnostic.json'))
    add("## 7. 约束分配与评价口径\n\n"
        "贪心方法先从预测净效用中扣除验证选定的双人保守项，再按效用除以曝光成本的alpha次幂排序；依次选入仍满足预算且与已选玩家不冲突的正价值活动。确定性平局使用候选编号。"
        "个人推荐与联合推荐都从同一合法候选池派生。固定玩伴对照使用互相选定最小编号好友的保守规则，其差距不能概括所有可能的固定玩伴方法。\n\n"
        "MILP使用相同预测器和保守扣分，选择0/1候选变量，限制每名用户至多参加一次活动、总曝光不超过预算。求解器的最优性或gap只针对这些预测分数和候选；即使完全求解，也不保证真实效用最优。"
        "使用模拟真值的MILP另列为oracle参照，不能作为可部署方法。严格加性负控制使用MILP比较，避免把贪心启发式本身的排序误差误解释成联合收益。\n\n"
        "主要指标是所选活动期望净效用之和除以市场名单中的用户数。分母包括没有被分配活动的用户，不是参与者人数，也不是独立用户数量。实际执行净效用采用同一候选保存的随机执行结果计算。"
        "配对区间通过重采样市场计算，训练模型和模拟世界种子固定；市场名单可能重叠，因此区间不是多种子稳健性证明，也不是独立用户总体推断。\n\n" +
        source_note("src/togetherplay/allocation.py", "src/togetherplay/experiment.py", "results/market_metrics.csv", "audit/strict_additive_control.json"))
    add("## 8. 八机制A/B测试结果\n\n"
        f"本次实际保存 {integer(sum(test_groups.values()))} 个机制-市场评价情境，主分析固定为coordination/B；其余机制用于展示条件变化下的行为。"
        "不从下表事后挑选效果最好的场景替换主结论。所有表中数值为V1模拟期望净效用/用户机会；训练覆盖与恒定列缺陷影响这些模型对市场候选的预测，不能把差值视为已隔离的架构贡献。\n\n" + source_note("results/main_comparison.csv", "results/paired_contrasts.csv"))
    for regime, description in [('A','已见共同反馈好友对的新情境'),('B','留出共同反馈好友对')]:
        rows=[]
        for family in config['families']:
            selected_name=selections[family]['selected_tabm']
            values={m:row_where(main,family=family,regime=regime,method=m) for m in [selected_name,'symmetric_mlp','hgb','independent_ensemble','personal_only']}
            contrast=row_where(contrasts,family=family,regime=regime,baseline='symmetric_mlp')
            rows.append((FAMILY_ZH[family],fmt(values[selected_name]['expected_net_per_user']),fmt(values['symmetric_mlp']['expected_net_per_user']),fmt(values['hgb']['expected_net_per_user']),fmt(values['independent_ensemble']['expected_net_per_user']),fmt(values['personal_only']['expected_net_per_user']),percent(contrast['relative_percent']),f"[{float(contrast['ci_low']):.5f}, {float(contrast['ci_high']):.5f}]"))
        add(f"### 8.{'1' if regime=='A' else '2'} {regime}：{description}\n\n"+table(['机制','选定TabM','对称MLP','HGB','独立集成','仅个人','vs MLP','差值95%区间'],rows))
    primary_rows=[]
    for r in main:
        if r['family']=='coordination' and r['regime']=='B':
            primary_rows.append((MODEL_ZH.get(r['method'],r['method']),fmt(r['expected_net_per_user']),fmt(r['realized_net_per_user']),integer(r['joint_actions']),fmt(r['mean_exposures'],2)))
    add("### 8.3 主场景的动作与求解器对照\n\n"+table(['方法/策略','期望净效用','随机执行净效用','双人动作总数','平均曝光'],primary_rows)+"\n\n"
        "同一模型限制为个人、固定玩伴、邀请或双侧动作时，候选信息和平台预算不变，改变的是可选择的动作/伙伴空间。模型本身的预测误差与分配启发式可能使更大动作空间在真实模拟期望指标上没有收益；这些负向情况也保留。\n\n"+source_note('results/main_comparison.csv','results/market_metrics.csv'))
    comparative=[]
    for r in contrasts:
        if r['family']=='coordination' and r['regime']=='B':
            comparative.append((MODEL_ZH.get(r['baseline'],r['baseline']),fmt(r['difference']),percent(r['relative_percent']),f"[{float(r['ci_low']):.6f}, {float(r['ci_high']):.6f}]"))
    add("### 8.4 主场景配对差异\n\n"+table(['选定TabM相对基线','绝对差','相对变化','配对市场95%区间'],comparative)+"\n\n"
        "区间围绕差值而不是分别围绕两个独立均值构造。这里只描述固定世界、固定训练种子和既定市场生成器，不能解释为现实Steam用户满意度或推荐增量的置信区间。")
    add("## 9. 因子化推理与系统性能\n\n"
        "联合候选反复引用同一玩家、游戏和动作。首个线性层可以精确按这些输入块拆分：\n\n"
        "```text\nz = W_u x_u + W_v x_v + W_g x_g + W_a x_a + W_c x_context + b\n```\n\n"
        "把实体表投影提前缓存后，每个候选只需按索引取出静态部分，再计算不能复用的上下文项；相加后才执行ReLU和后续网络。TabM每分支的调制参数也纳入有效投影。"
        "实现先对表分块标准化，避免浮点相消；玩家交换复用相反角色缓存，动作和情境同时交换。缓存只用于eval模式，权重或标准化变化后必须重建。\n\n"
        "本次借鉴InferF关于连接与推理重复计算的动机，未部署其声明式优化器或Velox系统。[R4][R5] 数学等价性不能自动保证更快，缓存建立和索引访问也有成本，必须按工作负载实测。"
        "下列数值均来自原V1检查点；其等价性与计时不证明模型预测可靠，若后续修改预处理或权重，也不能直接沿用这些旧性能结果。\n\n"+source_note('src/togetherplay/factorized.py','scripts/benchmark_inference.py','reports/FRONTIER_IMPLEMENTATION_zh.md'))
    perf_rows=[]
    for r in performance['scoring']:
        cache=r.get('hot_initial_cache') or r.get('final_cache') or {}
        perf_rows.append((integer(r['candidate_count']),r['batch_size'],MODE_ZH[r['mode']],fmt(r['median_seconds'],3),fmt(r['rows_per_second'],0),fmt(r['speedup_vs_ordinary'],3),fmt(r['peak_rss_mib'],1),fmt(cache.get('projected_cache_bytes',0)/1024**2,1)))
    add("### 9.1 含特征展开的完整评分阶段\n\n"+table(['候选数','批大小','路径','中位秒','候选/秒','加速比','进程峰值MiB','投影缓存MiB'],perf_rows)+"\n\n"
        "普通路径包含真实特征拼接和完整网络计算；因子化路径包含索引取缓存、上下文处理和完整后续网络。冷缓存计入投影构建，热缓存不把一次性构建成本算入稳定评分。"
        "模型、实体表和源候选文件加载在三种路径中同样排除。每个规模/批大小/路径使用独立子进程；峰值内存为该进程ru_maxrss，包含解释器、模型、输入表、候选、输出和缓存，不能当作纯模型显存。\n\n"
        "百万候选工作负载从已保存真实好友合法候选整行有放回抽样，活动上下文随原行保留，较小规模使用同一抽样序列前缀。它测量重复引用结构下的计算性能，不代表观察到百万条独立真实共同游戏。来源文件哈希和抽样行号均保存。\n\n"+source_note('results/performance/inference_benchmark.json','results/performance/scoring.csv','results/performance/indices/'))
    cache_rows=[]
    for row in performance['scoring']:
        if row['mode']=='cold_factorized':
            times=sorted(row['cold_cache_build_seconds']);median=times[len(times)//2]
            cache_rows.append((integer(row['candidate_count']),row['batch_size'],fmt(median,4),fmt(min(times),4),fmt(max(times),4),fmt(row['final_cache']['projected_cache_bytes']/1024**2,1)))
    add("冷缓存构建成本另列如下，已经包含在对应冷路径总计时中，不重复加算。\n\n"+table(['候选数','批大小','缓存构建中位秒','最小秒','最大秒','缓存MiB'],cache_rows)+"\n\n缓存在本模型下增加约63 MiB投影数据，观察到的整个进程峰值差还包含分配器、输入和输出。当前存在较大计时波动，部分热缓存路径比冷路径更慢；三次记录不足以把所有条件下的差异解释成稳定系统规律。所有单次记录都保留，未只选最快一次。")
    workload_rows=[(integer(w['n']),integer(w['source_rows']),integer(w['unique_source_rows']),f"{100*(1-w['unique_source_rows']/w['n']):.2f}%") for w in performance['workloads']]
    add("### 9.2 重采样与数值一致性\n\n"+table(['工作负载行数','源候选行数','使用的不同源行','相对样本行重复率'],workload_rows)+"\n\n"
        f"所有普通/因子化比较的最大绝对误差为 {max_error:.9g}，FP32初始验收阈值为1e-5；逐组误差记录为 "
        f"{performance['all_absolute_error_checks_pass']}。相对误差使用1e-6分母下限，接近零的预测不能只看相对误差判断。"
        "已保存每组最坏误差的位置及原候选行号，完整预测可以用模型、源候选和抽样索引重建。\n\n"+source_note('results/performance/inference_benchmark.json','audit/factorized_performance_verification.json'))
    recommendation_rows=[]
    for r in performance['recommendation']:
        recommendation_rows.append((r['batch_size'],MODE_ZH[r['mode']],r['market_count'],fmt(r['median_batch_seconds'],3),fmt(r['mean_market_seconds']*1000,2),fmt(r['p95_market_seconds']*1000,2),fmt(r['speedup_vs_ordinary'],3),fmt(r['peak_rss_mib'],1)))
    add("### 9.3 候选生成到最终分配的完整流程\n\n"+table(['批大小','路径','市场数/轮','全批中位秒','平均毫秒/市场','P95毫秒','加速比','峰值MiB'],recommendation_rows)+"\n\n"
        "这里每次实际构造好友市场、生成合法候选，再评分并执行相同贪心分配。冷模式每轮市场批开始时清空缓存，在第一个市场建立一次，再在后续市场复用；热模式在计时前构建缓存。静态World/文件加载与事后哈希审计在各方法中同样排除。"
        f"候选池一致性检查为 {performance['all_candidate_pools_equal']}，选中动作一致性检查为 {performance['all_decisions_equal']}。"
        "首市场冷延迟、每市场候选数、缓存构建时间及每次重复的原始值均在JSON中保存。加速比采用三轮全批总耗时的中位数之比；表中平均毫秒则对全部重复的逐市场耗时取均值，两种聚合不同，不能用平均列直接复算该加速比。\n\n"
        "评分阶段加速不会等比例传递到完整流程：候选生成和贪心排序不由首层缓存加速。如果完整流程收益很小或为负，应按实际表格描述，不能只挑较快的评分微场景作为系统结论。\n\n"+source_note('results/performance/recommendation.csv','results/performance/inference_benchmark.json'))
    audit_rows=evidence_block(root)
    add("## 10. 功能测试、负控制和恢复证据\n\n"+table(['检查类别','记录判定','数量/范围','证据路径'],audit_rows)+"\n\n"
        "测试数量只代表实际执行的本次检查，不沿用历史11,623次或684,336条等旧规模。模型功能测试覆盖共享参数、独立分支监督、有限差分、角色交换、标准化、因子化一致性及缓存失效；协议测试覆盖图传播、概率、缺失反馈、候选和资源约束。\n\n"
        "严格加性负控制只有在双人价值严格等于两个个人价值且资源一致、候选完整的条件下才要求优化目标相等。完整恢复需要分别证明文件完整、检查点回放、独立指标复算以及至少一个配置从初始化重训；四者不能互相替代。跨目录恢复及远端交付状态以单独的《复现验收总报告》及对应审计为准。")
    if has_confirmed_defect:
        add("上述PASS说明对应保存数值、决策和实现检查可以复算，不表示研究设计无缺陷。新增分布诊断恰好揭示了此前一致性测试没有覆盖的失败模式：所有方法共享训练覆盖缺口，神经方法又采用了相同的零方差处理规则。HGB不使用神经网络的标准化前向，不能将-100输入放大机制直接套用于它。报告同时保留这些PASS及已确认缺陷，避免把可复算等同于结论可信范围不受限制。")
    market_audit = read_json(root/'audit/new_market_independent_verification.json',optional=True)
    checkpoint_audit = read_json(root/'audit/new_checkpoint_replay.json',optional=True)
    if market_audit and market_audit.get('status') == 'PASS':
        checked = market_audit['counts']
        add(f"独立市场核验实际覆盖 {integer(checked['markets'])} 个市场、{integer(checked['candidates'])} 条候选、"
            f"{integer(checked['fallback_obligations_checked'])} 次同游戏个人回退覆盖检查、{integer(checked['allocation_records_checked'])} 个分配记录和 "
            f"{integer(checked['action_records_checked'])} 条选中动作；另独立回放 {integer(checked['greedy_replays_checked'])} 次贪心决策。"
            f"重新计算的 {integer(market_audit['aggregate_method_rows'])} 行效用汇总、{integer(market_audit['aggregate_prediction_rows'])} 行预测误差和 "
            f"{integer(market_audit['paired_bootstrap_intervals_recomputed'])} 个配对区间均在保存的核验容差内一致。"
            "这些是本次保存市场与固定模拟世界的完整核对范围，并不扩展为真实用户效果或多种子稳健性证据。\n\n"+
            source_note('audit/new_market_independent_verification.json','scripts/verify_new_run.py'))
    if checkpoint_audit and checkpoint_audit.get('status') == 'PASS':
        add(f"独立检查点核验覆盖各机制B划分第一个市场上的 {integer(checkpoint_audit['model_replays'])} 个模型评价标识、"
            f"合计 {integer(checkpoint_audit['candidate_prediction_rows'])} 行候选预测，最大绝对差 {checkpoint_audit['max_abs_error']:.9g}。"
            "其中包括复用已训练检查点的两个固定宽度评价标识；这里的模型回放次数不等于新增拟合次数。\n\n"+
            source_note('audit/new_checkpoint_replay.json'))
    negatives = [r for r in contrasts if r['baseline']=='symmetric_mlp' and float(r['difference']) < 0]
    zero_intervals = [r for r in contrasts if r['baseline']=='symmetric_mlp' and float(r['ci_low']) <= 0 <= float(r['ci_high'])]
    hgb_comparisons = [r for r in contrasts if r['baseline']=='hgb']
    hgb_losses = [r for r in hgb_comparisons if float(r['difference']) < 0]
    add("## 11. 失败实验、局限性与合理结论\n\n"
        "已确认的首要实现问题是V1反馈训练与逐行验证没有覆盖非多人个人候选，恒定多人标记在市场上形成-100标准化输入。拟合完成、测试数值可复算以及参数预先冻结，都不能消除这个缺陷；原V1模型收益和分支消融因而只能作为受混杂的描述性结果。\n\n"
        f"所有已记录拟合中失败 {len(failed)} 次；所有机制A/B中，选定TabM相对对称MLP点估计为负的条件有 {len(negatives)} 个，配对区间跨零的条件有 {len(zero_intervals)} 个。"
        f"这些计数描述本轮条件比较，不能替代预先指定主场景的结果，也不能据此挑种子。相对HGB的 {len(hgb_comparisons)} 个机制/划分比较中，TabM点估计低于HGB的有 {len(hgb_losses)} 个；主场景相对HGB变化为 {percent(primary_hgb['relative_percent'])}。这项强基线负向结果与相对MLP的正向结果具有同等地位。\n\n"
        "第一，真实的是好友和拥有记录，邀请、同步、满意度及问卷类属性是合成变量。当前收益只能说明评分与分配方法能否利用既定模拟机制，不证明真实平台在线效果。\n\n"
        "第二，LightGCN的有限更新预算下没有保证胜过SVD或流行度；保持其作为既定主线模块有助于连续比较，但实际部署若追求质量，应重新验证底座选择。\n\n"
        "第三，TabM并非在每个场景都必然更好；主机制每类方法只比较两组预设配置，其他七机制沿用冻结配置而没有另搜，训练预算较小。独立集成匹配的是近似参数预算，计算量不完全相同；K=1也保留调制参数。\n\n"
        "第四，所有训练模型和隐藏世界使用固定种子，市场重采样区间不构成多种子或跨平台稳健性证明。市场中的用户可重复出现，尚未执行按独立用户或图社区的重采样推断。\n\n"
        "本次评分器直接预测活动总增量净效用，没有分别训练接受、参与和体验的多任务输出头，也没有逐人最低体验硬约束；不能声称最大化总效用就保证双方每个人都获得改善。\n\n"
        "第五，联合优化面向当前候选集合，候选广度限制了可达解；MILP只在给定预测值下求解，预测偏差仍会传递到选择。固定玩伴对照是明确但较保守的规则。\n\n"
        "第六，因子化只作用于可拆的首层仿射部分，后续非线性和候选交互仍需计算；缓存占内存且需更新。百万规模采用源候选重采样，生产环境中实体频率、模型更新和候选构造成本可能不同。\n\n"
        "第七，本轮实际运行设备为CPU。没有执行GPU显存或延迟测试，不能保证8GB显存的任意配置都可用；也没有完成分布式训练、实时流处理、3至6人活动或在线A/B实验。\n\n"
        "项目可交付的工作包括：将游戏、真实好友和推荐动作作为活动单元，建立参数高效集成及公平候选对照，验证首层关系计算复用，并记录发现缺陷的诊断链路。原V1的纯架构质量收益尚未被隔离证明；效率结果只对对应检查点和工作负载有效。")
    add("## 12. 资源记录与可重现范围\n\n"+table(['项目','本次记录'],[
        ('Python',environment.get('python','未记录').split('\n')[0]),('PyTorch',environment.get('torch','未记录')),
        ('设备','CPU；无GPU性能测试'),('逻辑CPU',environment.get('logical_cpus','未记录')),
        ('正式训练线程配置',config['threads']),('世界/训练种子',config['seed']),
        ('全部联合拟合训练循环时间之和',f'{training_seconds:.2f}秒'),('拟合加逐轮验证时间之和',f'{fit_seconds:.2f}秒'),
        ('主搜索拟合数',len(search)),('附加冻结配置拟合数',len(trials)-len(search)),
        ('实际测试市场情境数',sum(test_groups.values())),
    ])+"\n\n"
        "时间之和来自各试验内部计时，尚不包含所有数据生成、验证市场策略搜索、测试MILP、报告、归档和网络传输，不能当作完整任务墙钟时间。"
        "旧历史核验和新训练可能使用不同已记录依赖版本；实际数值恢复以保存的检查点、配置和当前依赖为准。重新运行完整搜索的命令已提供，但只有存在对应新运行记录时才能宣称该搜索又执行过一遍。\n\n"+source_note('audit/environment.json','results/all_training_trials.json','configs/cpu_rebuild.json'))
    add("## 13. 文献与可检查来源\n\n"
        "[R1] He等，LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation，SIGIR 2020。https://arxiv.org/abs/2002.02126\n\n"
        "[R2] Gorishniy、Kotelnikov、Babenko，TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling，ICLR 2025。https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html\n\n"
        "[R3] TabM作者官方实现与训练说明；BatchEnsemble原始研究（ICLR 2020）。https://github.com/yandex-research/tabm ；https://arxiv.org/abs/2002.06715\n\n"
        "[R4] Chowdhury等，InferF: Declarative Factorization of AI/ML Inferences over Joins，2025年预印本。https://arxiv.org/abs/2511.20489\n\n"
        "[R5] SIGMOD 2026官方录用名单，核实InferF标题及作者。https://2026.sigmod.org/sigmod_papers.shtml\n\n"
        "文献来源检索于2026-11-04。本报告没有复制原论文实验结果作为本项目结果。每节已给出当前工程的相对证据路径；原始CSV、逐市场NPZ、模型检查点、日志和独立核验脚本共同构成本次证据。")
    guard_sections, guard_sources = build_guard_sections(root)
    pieces.extend(guard_sections)
    report = "\n\n".join(pieces) + "\n"
    guide = build_guide(root,config,selections,trained,training_seconds,fit_seconds,performance,generated)
    out = root / 'reports';out.mkdir(exist_ok=True)
    (out/'TECHNICAL_REPORT_zh.md').write_text(report,encoding='utf-8')
    (out/'REPRODUCTION_GUIDE_zh.md').write_text(guide,encoding='utf-8')
    sources = set(required)
    sources.update(guard_sources)
    sources.update(f'audit/selection_{f}.json' for f in config['families'])
    sources.update(p for _,_,_,p in audit_rows if (root/p).is_file())
    if inference_timing:sources.add('results/model_inference_timing.csv')
    for name in ['audit/pre_test_fixed_width_ablation.json','audit/branch_diversity.json',
                 'audit/environment.json','audit/feature_lineage.json','audit/joint_protocol_before_training.json',
                 'audit/factorized_performance_verification.json','source_data_builder/README.md',
                 'historical_reference/source/README.md','historical_reference/source/source_manifest.json',
                 'audit/distribution_shift_diagnostic.json',
                 'scripts/build_technical_report.py','scripts/verify_new_run.py','scripts/benchmark_inference.py','run.py']:
        if (root/name).is_file():sources.add(name)
    sources.update(str(path.relative_to(root)) for path in (root/'src/togetherplay').glob('*.py'))
    manifest={p:sha256(root/p) for p in sorted(sources)}
    dump={'generated_at':generated,'source_files':manifest,'outputs':{name:sha256(out/name) for name in ['TECHNICAL_REPORT_zh.md','REPRODUCTION_GUIDE_zh.md']},
          'policy':'No new training or selection performed. Missing optional evidence is NOT VERIFIED. Historical and new numerical results remain distinct.'}
    (root/'audit'/'technical_report_sources.json').write_text(json.dumps(dump,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'generated_reports':['reports/TECHNICAL_REPORT_zh.md','reports/REPRODUCTION_GUIDE_zh.md'],'source_count':len(manifest),'characters':len(report)},ensure_ascii=False))


def build_guide(root,config,selections,trials,training_seconds,fit_seconds,performance,generated):
    chosen=selections['coordination']['selected_tabm'];rec=selections['coordination']['models'][chosen]
    checkpoint=rec['checkpoint'];pol=rec['validation_policy']
    inspection=[]
    for label,path in [('数据来源全量审计','audit/data_restore.json'),('模型功能测试','audit/model_functional_tests.json'),('协议测试','audit/protocol_tests.json'),('独立新运行核验','audit/new_run_verification.json'),('检查点回放','audit/new_model_replay.json'),('冻结配置重训','audit/frozen_configuration_refit.json')]:
        inspection.append((label,status(read_json(root/path,optional=True)),path))
    return f'''# 《一起玩什么》工程复现手册

版本：{config['version']}。报告任务日期：{generated}。

## 1. 先明确要执行哪一种复现

“文件完整”“检查点能推理”“指标能独立复算”“一个配置从初始化重训”“整套搜索重新运行”是不同任务。本工程分别提供命令，不能只解压成功就写成训练复现成功。本次报告中的实验、数据及性能结论见 `TECHNICAL_REPORT_zh.md`；交付、跨目录恢复和远端备份状态见独立验收总报告。

原冻结V1已经发现训练覆盖与零方差特征处理缺陷，详见技术报告第6.6节及 `audit/distribution_shift_diagnostic.json`。未带guard前缀的训练和回放入口用于恢复和复算V1，成功回放不表示这一缺陷已修复，也不能把原分支消融作为纯架构收益证据。修复补充研究使用单独的guard入口、检查点和新事件结果，见第11节，不覆盖原结果。

先解压完整工程包，进入包含 `run.py` 的工程根目录。只下载GitHub上的小型源码不足以运行已保存结果回放：还必须有对应数据、映射、检查点、逐市场预测、配置和SHA256清单。

## 2. 环境安装

本次实测使用Python 3.12.14、CPU版PyTorch 2.15.0，完整版本记录在 `requirements.txt` 和 `audit/environment.json`。创建独立Python环境后安装依赖：

```bash
python -m venv .venv
```

先激活刚建立的环境：Linux/macOS用 `source .venv/bin/activate`；Windows PowerShell用 `.venv\\Scripts\\Activate.ps1`。然后执行：

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

这些是供另一台机器使用的安装步骤；本次托管环境使用已经记录的依赖目录，没有声称在每个操作系统上都安装验证过。

默认入口使用CPU和相对路径，不需要本地CUDA。若想改GPU，需要修改设备管理并重新核验精度、显存和耗时；当前没有GPU性能证据。首次运行建议保留 `configs/cpu_rebuild.json` 中的线程数 {config['threads']}，避免把多进程同时争用CPU的结果当作公平性能比较。

## 3. 使用保存检查点与结果

```bash
python run.py integrity
python run.py test
python run.py verify
python run.py replay
python run.py demo --study v1 --family coordination --regime B --market 0
```

`integrity`按 `manifests/SHA256.json` 检查文件字节；`test`运行当前测试模块；`verify`独立核对协议、底座、负控制、逐市场指标和决策；`replay`从检查点重新计算保存案例的预测和贪心选择，已有基准记录时将新审计写入 `audit/reruns/`；`demo`展示保存结果中的一个预定市场。

演示只打印离线模拟推荐，不联系Steam、不发送好友邀请。输出中的模拟期望净效用不是真实玩家反馈。

当前相关证据：

{table(['任务','实际保存的判定','证据'],inspection)}

表中PASS仅指对应文件记录的范围，不证明候选分布和预处理设计无缺陷。聚合入口、跨目录恢复与完整搜索是否实际执行，以各自审计记录为准，不因命令存在而自动视为完成。

## 4. 数据位置与从附件恢复

完整交付包已包含本次活动数据：`data/dense_capped2000`、游戏目录与映射、训练期统计、可观察特征及合成日志。用户编号和游戏编号必须来自同一版本映射，不能与历史03/04工程的匿名编号混用。

03/04历史工程的38份原源码及依赖文件另保存在 `historical_reference/source/`，另附来源说明，逐文件来源见该目录的 `source_manifest.json`。这些源码不等于历史运行所需的全部大数据与权重；重做历史03/04检查点任务仍需用户对应原附件。原历史密集模拟器及前沿权重的缺失边界也不因恢复这些早期源码而消失。

若从原02号包重做准备，先继续解压其内层 `Steam_Dense_Friends_2026-11-03.zip`，得到 `dense_friends_dataset` 目录，再运行：

```bash
python run.py prepare --source /实际路径/dense_friends_dataset
```

该命令复制同一冻结密集队列并重建训练期特征，不是重新从全部原始Steam用户筛选密集核心。需要全量来源核对时，使用 `scripts/audit_data.py --help` 查看明确的原始和密集数据路径参数，并对照 `reports/ATTACHMENT_DATA_AUDIT_zh.md`。01号原始CSV用于审计；普通检查点回放只需要工程内已冻结的数据子集。

原始密集队列构造源码也已经保存在 `source_data_builder/`，11份原文件及其SHA256来源记录可检查。若要从01号内层原始ZIP重新执行用户筛选、时长聚合、好友图和候选构建，可按该目录README运行：

```bash
python source_data_builder/run.py rebuild --archive /实际路径/Steam_source.zip --dest /实际路径/dense_rebuilt
```

`--archive`必须指向01号包中的内层Steam原始ZIP，不能传01号外层分类包；输入目录结构和归档哈希见 `source_data_builder/README.md`。这一完整原始构造链路本次没有重新运行；本次实际完成的是源码恢复、入口与语法检查、全部所选队列原始记录认证。原构造器依赖单独保留，建议用独立环境，避免覆盖当前训练依赖。

## 5. 在新目录重新训练

避免覆盖已验收的基准目录。目标目录必须不存在：

```bash
python run.py full --dest ../TogetherPlay_fresh_training
```

当前 `full` 的实际顺序是：复制本工程数据和代码到新目录，清空复制目录中的结果、检查点、模拟日志及旧constant_guard审计，再从初始化训练底座、重新生成模拟日志、训练联合模型、评价、独立验证与检查点回放。它不执行原始Steam密集队列重筛选，也不自动重做guard研究、性能基准、PDF报告、远端上传或完整发布打包。

当前 `full` 入口不会把自定义 `--config` 透传给复制目录中的子任务，因此本节完整重跑说明仅针对打包的默认 `configs/cpu_rebuild.json`。自定义配置不属于本文所描述的完整重跑入口范围。第二次 full 完整调参未执行，状态为 NOT VERIFIED。

在自行建立的干净工程目录中，也可使用以下分步入口。该目录须已有源码、配置和冻结数据，但没有旧结果、旧检查点、模拟日志及guard冻结记录；不要把完整交付目录直接当作干净目录执行这些训练命令。

```bash
python run.py backbone
python run.py train
python run.py evaluate
python run.py verify
python run.py replay
```

测试前必须存在全部冻结配置记录。主分析固定为coordination/B；其他机制结果仍全部保存，不用最好的测试场景替换主场景。修改随机种子、成本、特征或模拟器后应建立新版本目录，不能沿用旧检查点和旧成绩。

当前配置中LightGCN每学习率执行 {config['backbone']['epochs']} 次更新，每次采样 {config['backbone']['samples_per_epoch']:,} 个BPR三元组；这里的一轮不是全量数据epoch。35次联合神经拟合都完整执行 {config['joint']['epochs']} 轮，没有实际早停；每轮遍历当前完整反馈训练行，之后选逐轮验证RMSE最低的检查点。主机制8类方法各2组预设配置：神经模型配对width/lr，HGB配对叶节点数/学习率。另按确定性规则增加2个已训练宽48检查点的辅助评价标识，不增加拟合；其余7机制仅用主机制冻结配置重训4类方法。

本次已记录的全部联合拟合训练循环计时之和为 {training_seconds:.2f} 秒，拟合加逐轮验证计时之和为 {fit_seconds:.2f} 秒。它们都不是完整任务墙钟时间：还需额外的数据生成、验证策略评价、测试MILP、独立核验和归档。另一台机器的CPU、内存带宽和库版本不同，不能直接承诺相同耗时。

## 6. 只重训一个冻结配置

```bash
python run.py refit
```

命令读取主机制验证选中的 `{MODEL_ZH.get(chosen,chosen)}` 配置，使用保存训练日志从初始化重新训练，并在同一验证输入上比较原模型和新模型。首次结果写入 `audit/frozen_configuration_refit.json` 及其比较数组；再次运行写入 `audit/reruns/`，保护发布基准记录。这只证明一个配置的重训范围，不意味着整套配置搜索又执行过一次。

## 7. 因子化性能复算

先确认没有其他训练或性能任务争用CPU，再运行：

```bash
python run.py benchmark --checkpoint {checkpoint} --alpha {pol['alpha']} --penalty {pol['penalty']} --output audit/reruns/performance_v1 --verification-output audit/reruns/performance_v1_verification.json
```

默认测1万、10万、100万候选，批大小1024/8192，普通/冷缓存/热缓存三条路径，各3次，并另测24个真实验证好友市场的完整推荐流程。源候选是已保存验证NPZ，百万规模是整行重采样，context不改写。

脚本保存源文件哈希、抽样索引、独立进程峰值RSS、缓存成本、逐市场决策和误差最坏行。评分阶段与完整推荐流程分别写表，任何数值或决策一致性失败都导致非零退出。冷缓存指投影缓存重新构建，不是操作系统页缓存或首次Python启动。

当前保存的性能证据是 `results/performance/inference_benchmark.json` 和 `audit/factorized_performance_verification.json`；上面的复算命令将新结果写到独立的 `audit/reruns/`，保留正式结果及其哈希。每次复算都应选尚未使用的输出目录，后续重复可加日期或序号。重新计时会受实际机器负载影响；不能只选择最快的一次替换3次记录。

## 8. 在全新目录恢复保存结果

```bash
python run.py restore --dest ../TogetherPlay_restore_check
```

目标目录必须不存在。该入口复制已保存工程，并在新目录运行哈希检查、V1检查点回放和独立验证；检测到已保存guard应用时，还会运行guard-replay与guard-verify。它不训练新模型。审计脚本的重跑输出应进入独立重跑目录，避免修改发布清单所覆盖的基准证据。

“从新目录恢复了已有权重”与“从初始化重新训练出相同模型”分别由restore和refit支持；完整搜索的重新运行需要full的独立运行记录。

## 9. 重新生成报告

结果全部就绪后执行：

```bash
python scripts/build_technical_report.py
python scripts/render_technical_pdf.py
```

报告生成器不训练、不调参、不选择新的测试结果；它读取固定CSV、JSON和源代码说明。必要结果缺失会报错；可选审计记录缺失会标NOT VERIFIED。技术报告的输入文件哈希记录在 `audit/technical_report_sources.json`。

PDF排版入口默认处理技术报告、历史复现报告、前沿验证报告、工程复现手册及验收总报告五份Markdown。其他报告生成器和交付审计需先按各自说明完成；重新排版不会自动补齐缺少的实验或验收证据。

PDF使用工程附带的Noto Sans SC字体和SIL OFL许可证；正式文件应继续经过Poppler渲染和视觉检查。首次PDF创作的宿主技能标记属于本次托管流程，用户在本地运行排版脚本不需要该宿主内部路径。

## 10. 文件定位与常见问题

{table(['目录/文件','用途'],[
    ('src/togetherplay/','数据、LightGCN、独立模拟器、联合模型、缓存、分配与评价'),
    ('source_data_builder/','原始Steam至密集好友队列构造源码；本次未重新执行完整rebuild'),
    ('historical_reference/source/','03/04原源码与README；历史大数据和权重仍依赖对应原附件'),
    ('configs/cpu_rebuild.json','固定种子、训练预算、模拟成本、候选规则和主分析声明'),
    ('data/dense_capped2000/','当前真实用户映射、拥有记录、好友边和好友游戏候选'),
    ('data/simulation/','每机制训练和验证情境；参与、缺失反馈及加权训练标签'),
    ('checkpoints/','底座与联合模型；不要只保存导出向量而删除模型结构和权重'),
    ('results/predictions/','逐市场候选、真值、执行结果、模型预测和选中动作'),
    ('results/all_training_trials.json','成功与失败试验、参数、每轮日志和验证策略'),
    ('audit/','本次数据、模型、协议、回放、重训和性能核验'),
    ('reports/','技术报告、历史对照、方法适配、复现指南和验收材料'),
    ('manifests/SHA256.json','发布文件哈希；修改任何受覆盖文件后须作为新版本重新打包'),
])}

若提示文件不存在，先检查是否只拿到了源码包；若出现映射越界，检查是否混入03/04历史队列；若预测可以回放而训练不一致，先比较依赖版本、线程数、种子和保存配置。不要删除失败记录后宣布通过。

主研究不要求xgboost，`requirements.txt`中的xgboost仅用于可选历史04检查点回放。报告中没有安装或测试过的GPU、分布式框架及在线系统，不属于当前已验收的功能。

## 11. 单独恢复与复算guard补充研究

先核验保存的修复检查点和新事件结果：

```bash
python run.py guard-replay
python run.py guard-verify
python run.py demo --study guard --family coordination --regime B --market 0
```

这些入口处理 `checkpoints/constant_guard/` 和 `results/constant_guard/`，不替换V1。公开入口自行设置工程模块路径，用户不需要手动配置PYTHONPATH。`demo`默认仍为v1，因此查看修复研究时必须显式写 `--study guard`。

如要从一套重新生成的V1开始重做这一干预，应在新的工作目录先完成第5节的完整V1流程，再按顺序运行：

```bash
python run.py guard-prepare
python run.py guard-apply
python run.py guard-evaluate
python run.py guard-replay
python run.py guard-verify
```

`guard-prepare`冻结来源哈希、严格常数列规则、模型与策略以及新事件随机流；`guard-apply`复制模型并将首层对应列归零，检查全部训练及逐行验证前向；`guard-evaluate`按冻结种子生成新事件并评价；其余两条用于回放与独立核验。准备和应用入口拒绝覆盖已有研究，不能在已验收目录反复运行后挑选结果。它们都不是联合模型重训，原V1选定的策略也没有因guard重新调优。

guard检查点的独立性能入口为：

```bash
python run.py benchmark --checkpoint checkpoints/constant_guard/coordination/tabm8.pt --alpha 1.0 --penalty 0.0 --output audit/reruns/performance_guard --verification-output audit/reruns/performance_guard_verification.json
```

它与V1基准采用相同规模、批大小、3次重复和24市场，新复算写入 `audit/reruns/`，不会覆盖 `results/constant_guard_performance/` 的正式实测记录。示例目录应当尚未存在，后续复算另加未使用的后缀；两套性能必须分别读取，不能拿旧权重的计时当作新权重实测。重新测量前确认没有训练、市场评价或独立验证同时争用CPU。原实际执行命令保存在 `audit/constant_guard_performance_execution.json`，它是已运行证据，不应在原交付目录照抄覆盖。

修复研究属于发现V1缺陷后的工程补充；训练期严格常数屏蔽不等于补齐个人游戏的训练分布。新事件继续使用相同用户、底座和模拟世界，效果范围以技术报告第14节及对应审计为准。
'''


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    build(args.root.resolve())

# 生成技术报告
