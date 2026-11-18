#!/usr/bin/env python3
"""Check rendered Markdown table numbers independently against final CSV/JSON."""
import csv,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'reports/TECHNICAL_REPORT_zh.md').read_text()
checks=[]
def csv_rows(path):
    with (ROOT/path).open() as f:return list(csv.DictReader(f))
def rows_after(title):
    remaining=text.split(title,1)[1].splitlines();rows=[];active=False
    for line in remaining:
        if line.startswith('|'):
            cells=[s.strip() for s in line.strip('|').split('|')]
            if all(re.fullmatch(r':?-{2,}:?',c) for c in cells):continue
            rows.append(cells);active=True
        elif active:break
    return rows[1:]
def close(actual,expected,tolerance=5.01e-7):
    actual=float(actual.replace(',',''));expected=float(expected)
    assert abs(actual-expected)<=tolerance,(actual,expected,tolerance)
    checks.append({'actual':actual,'expected':expected,'abs_error':abs(actual-expected),'tolerance':tolerance})
def unique(rows,**keys):
    found=[r for r in rows if all(r[k]==v for k,v in keys.items())]
    assert len(found)==1,(keys,len(found));return found[0]

raw=csv_rows('results/backbone_metrics.csv');printed=rows_after('## 4. 个人偏好底座')
assert len(printed)==len(raw)==6
for row in printed:
    source=unique(raw,model=row[0],split='2' if row[1]=='验证' else '3')
    close(row[2],source['recall20']);close(row[3],source['ndcg20']);close(row[4],source['users'],0)
main=csv_rows('results/main_comparison.csv');contrast=csv_rows('results/paired_contrasts.csv')
families={'无额外共同体验':'null','固定陪伴':'fixed','节奏相似':'similarity','能力互补':'complement','技能匹配':'skill','时间协调':'coordination','非对称冲突':'conflict','能力门槛':'threshold'}
for regime,title in [('A','### 8.1 A：'),('B','### 8.2 B：')]:
    rows=rows_after(title);assert len(rows)==8
    assert {families[r[0]] for r in rows}==set(families.values())
    for row in rows:
        family=families[row[0]];selection=json.loads((ROOT/'audit'/f'selection_{family}.json').read_text())
        for i,method in enumerate([selection['selected_tabm'],'symmetric_mlp','hgb','independent_ensemble','personal_only'],1):
            close(row[i],unique(main,family=family,regime=regime,method=method)['expected_net_per_user'])
        source=unique(contrast,family=family,regime=regime,baseline='symmetric_mlp')
        close(row[6].strip('%'),source['relative_percent'],.00501)
        low,high=row[7].strip('[]').split(',')
        close(low,source['ci_low'],.00000501);close(high,source['ci_high'],.00000501)
models={'普通MLP':'plain_mlp','对称MLP':'symmetric_mlp','HGB':'hgb','独立MLP集成':'independent_ensemble','TabM式 K=1':'tabm1','TabM式 K=4':'tabm4','TabM式 K=8':'tabm8','TabM式 K=16':'tabm16','TabM式 K=1 宽48':'tabm1_width48','对称MLP 宽48':'symmetric_mlp_width48'}
prediction=csv_rows('results/prediction_metrics.csv');selection=json.loads((ROOT/'audit/selection_coordination.json').read_text())
rows=rows_after('### 6.1 主场景模型对照');assert len(rows)==10
for row in rows:
    name=models[row[0]];r=unique(prediction,family='coordination',regime='B',model=name)
    close(row[4],r['rmse']);close(row[5],r['mae']);close(row[6],unique(main,family='coordination',regime='B',method=name)['expected_net_per_user'])
rows=rows_after('### 6.3 测试前冻结的固定宽度对照');assert len(rows)==5
for row in rows:
    name=models[row[0]];record=selection['models'][name]
    close(row[1],record['training_spec']['width'],0);close(row[2],record['training_spec']['lr'],0)
    close(row[4],unique(prediction,family='coordination',regime='B',model=name)['rmse'])
    assert row[6]==record['checkpoint']
performance=json.loads((ROOT/'results/performance/inference_benchmark.json').read_text());mode={'普通':'ordinary','因子化冷缓存':'cold_factorized','因子化热缓存':'hot_factorized'}
rows=rows_after('### 9.1 含特征展开的完整评分阶段');assert len(rows)==18
for row in rows:
    r=next(r for r in performance['scoring'] if r['candidate_count']==int(row[0].replace(',','')) and r['batch_size']==int(row[1]) and r['mode']==mode[row[2]])
    close(row[3],r['median_seconds'],.000501);close(row[4],r['rows_per_second'],.501);close(row[5],r['speedup_vs_ordinary'],.000501);close(row[6],r['peak_rss_mib'],.0501)
rows=rows_after('### 9.3 候选生成到最终分配的完整流程');assert len(rows)==6
for row in rows:
    r=next(r for r in performance['recommendation'] if r['batch_size']==int(row[0]) and r['mode']==mode[row[1]])
    close(row[3],r['median_batch_seconds'],.000501);close(row[4],r['mean_market_seconds']*1000,.00501);close(row[5],r['p95_market_seconds']*1000,.00501);close(row[6],r['speedup_vs_ordinary'],.000501)
assert '+33.39%' in text and '-3.31%' in text and '0.166245' in text
assert '24' in text and '62.8' in text and '客户端任务日期' in text
checked_tables=['backbone (6 rows)','eight families A/B including literal null (16 rows)','ten primary predictors','five fixed-width controls','all eighteen scoring cells','all six recommendation cells']
diagnostic_path=ROOT/'audit/distribution_shift_diagnostic.json'
if diagnostic_path.is_file():
    diagnostic=json.loads(diagnostic_path.read_text())
    if diagnostic['status']=='CONFIRMED':
        assert '不能作为纯TabM优势的因果证据' in text
        rows=rows_after('### 6.6 事后确认的V1缺陷');assert len(rows)==4
        for row,key in zip(rows,['tabm8_all','tabm8_multiplayer','tabm8_nonmp','k1_width48_nonmp']):
            record=diagnostic['primary_summary'][key]
            close(row[1],record['n'],0)
            for i,field in enumerate(['rmse','bias','prediction_mean','truth_mean'],2):close(row[i],record[field])
        rows=rows_after('保持权重、其余输入与原真值不变');assert len(rows)==2
        for row in rows:
            record=next(r for r in diagnostic['input_only_probes'] if r['regime']=='B' and r['model']==models[row[0]])
            close(row[1],record['n'],0);close(row[2],record['original_nonmp']['rmse']);close(row[3],record['probe_nonmp']['rmse'])
        checked_tables.append('confirmed V1 coverage defect and diagnostic probes (6 rows)')
guard_results=ROOT/'results/constant_guard/main_comparison.csv'
if guard_results.is_file():
    guard_main=csv_rows('results/constant_guard/main_comparison.csv')
    guard_prediction=csv_rows('results/constant_guard/prediction_metrics.csv')
    guard_contrast=csv_rows('results/constant_guard/paired_contrasts.csv')
    guard_models={**models,'原TabM8（新事件同池）':'original_tabm8'}
    rows=rows_after('### 14.3 新事件主场景模型结果');assert len(rows)==11
    for row in rows:
        name=guard_models[row[0]]
        metric=unique(guard_main,family='coordination',regime='B',method=name)
        errors=[r for r in guard_prediction if r['family']=='coordination' and r['regime']=='B' and r['model']==name]
        if len(errors)==1:
            close(row[1],errors[0]['rmse']);close(row[2],errors[0]['mae'])
        else:assert row[1:3]==['未记录','未记录']
        close(row[3],metric['expected_net_per_user']);close(row[4],metric['users'],0)
    if (ROOT/'results/constant_guard/prediction_error_groups.csv').is_file():
        grouped=csv_rows('results/constant_guard/prediction_error_groups.csv')
        rows=rows_after('主场景按多人标记分组的预测误差如下');assert len(rows)==8
        for row in rows:
            source=unique(grouped,family='coordination',regime='B',model=guard_models[row[0]],group='multiplayer_active' if row[1]=='多人标记=1有效候选' else 'nonmultiplayer_active')
            close(row[2],source['rows'],0)
            for i,field in enumerate(['rmse','mae','bias'],3):close(row[i],source[field])
        checked_tables.append('guard primary multiplayer/nonmultiplayer error groups (8 rows)')
    rows=rows_after('### 14.4 相同宽度与学习率的修复后分支对照');assert len(rows)==5
    for row in rows:
        name=guard_models[row[0]];close(row[1],48,0);close(row[2],.001,0)
        close(row[3],unique(guard_prediction,family='coordination',regime='B',model=name)['rmse'])
        close(row[4],unique(guard_main,family='coordination',regime='B',method=name)['expected_net_per_user'])
    rows=rows_after('### 14.5 全部机制A/B与同池原模型比较');assert len(rows)==16
    for row in rows:
        family,regime=families[row[0]],row[1]
        for i,name in enumerate(['tabm8','symmetric_mlp','hgb','independent_ensemble','original_tabm8'],2):
            close(row[i],unique(guard_main,family=family,regime=regime,method=name)['expected_net_per_user'])
        close(row[7],unique(guard_contrast,family=family,regime=regime,baseline='original_tabm8')['difference'])
    checked_tables.append('guard fresh-event model, fixed-width and all 16 family/regime tables (32 rows)')
guard_performance_path=ROOT/'results/constant_guard_performance/inference_benchmark.json'
if guard_performance_path.is_file():
    guarded=json.loads(guard_performance_path.read_text())
    rows=rows_after('### 15.1 修复检查点评分');assert len(rows)==18
    for row in rows:
        r=next(r for r in guarded['scoring'] if r['candidate_count']==int(row[0].replace(',','')) and r['batch_size']==int(row[1]) and r['mode']==mode[row[2]])
        close(row[3],r['median_seconds'],.000501);close(row[4],r['rows_per_second'],.501);close(row[5],r['speedup_vs_ordinary'],.000501);close(row[6],r['peak_rss_mib'],.0501)
    rows=rows_after('### 15.2 修复检查点完整推荐流程');assert len(rows)==6
    for row in rows:
        r=next(r for r in guarded['recommendation'] if r['batch_size']==int(row[0]) and r['mode']==mode[row[1]])
        close(row[3],r['median_batch_seconds'],.000501);close(row[4],r['mean_market_seconds']*1000,.00501);close(row[5],r['p95_market_seconds']*1000,.00501);close(row[6],r['speedup_vs_ordinary'],.000501)
    checked_tables.append('guard all eighteen scoring and six recommendation cells')
result={'status':'PASS','scalar_values_checked':len(checks),'checked_tables':checked_tables,
        'maximum_rounded_abs_difference':max(r['abs_error'] for r in checks),
        'maximum_difference_as_fraction_of_display_tolerance':max(r['abs_error']/r['tolerance'] for r in checks if r['tolerance']>0),
        'rounding_note':'Absolute differences have different units; the largest absolute difference is candidate throughput rounded to an integer. Every cell is checked against its own displayed precision.',
        'scope':'CSV/JSON numerical agreement at displayed rounding; does not claim PDF visual QA or completion of other audit stages.'}
(ROOT/'audit/report_content_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False))

# 核对报告表格
