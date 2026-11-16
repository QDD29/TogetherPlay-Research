"""Summarize saved formal results only; never train, call a model, or change labels."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import statistics
from monitor import snapshot

ROOT=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def lines(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]

def main():
    state=snapshot()
    strategies=('active_agent','active_score','random')
    if not all(state['runs'][s]['results_ready'] for s in strategies):
        raise RuntimeError('All three formal strategy results must exist before comparative reporting')
    pool={c['context_id']:c for c in lines(ROOT/'data/contexts.jsonl')}
    reports={}
    for strategy in strategies:
        folder=ROOT/'runs'/f'openai_{strategy}'
        manifest=read(folder/'dataset/frozen_manifest.json')
        rows=lines(folder/'dataset/test.jsonl')
        results=read(folder/'results/summary.json')
        if results['label_source']!='frozen_llm_simulation': raise RuntimeError('Wrong teacher source')
        if results['seed']!=17: raise RuntimeError('Wrong seed')
        actuals=[r['behavior'][role] for r in rows for role in ('u','v') if r['behavior_mask'][role]]
        counts=Counter(actuals)
        majority=max(counts.values())/len(actuals)
        for kind,metric in results['models'].items():
            prov=read(folder/'models'/kind/'provenance.json')
            if prov['device']!='cuda' or prov['seed']!=17 or prov['cpu_smoke_only']: raise RuntimeError('Formal device/seed violation')
            metric['best_epoch']=prov['best_epoch']
            metric['training_seconds']=prov['training_wall_seconds']
            if kind=='ptabm_no_behavior': continue
            predictions=lines(folder/'results'/kind/'predictions.jsonl')
            matrix=[[0]*3 for _ in range(3)]
            for row,pred in zip(rows,predictions):
                if (row['context_id'],row['action'])!=(pred['context_id'],pred['action']): raise RuntimeError('Alignment')
                for role in ('u','v'):
                    if row['behavior_mask'][role]:
                        probs=pred['behavior_probabilities'][role]
                        matrix[row['behavior'][role]][max(range(3),key=lambda i:probs[i])]+=1
            metric['behavior']['confusion_actual_rows_predicted_columns']=matrix
            recalls=[matrix[k][k]/sum(matrix[k]) for k in range(3) if sum(matrix[k])]
            metric['behavior']['balanced_accuracy_observed_classes']=statistics.mean(recalls)
            metric['behavior']['majority_baseline_accuracy']=majority
        reports[strategy]={'manifest':manifest,'results':results,'test_majority_accuracy':majority,
            'teacher_quality':read(folder/'audits/teacher_quality.json'),
            'historical_cost':read(folder/'audits/logical_generation_cost.json'),
            'latest_generation_session':read(folder/'audits/generation_session.json'),
            'generation_session_scope':'Most recent successful process only; resumes/recovery may omit earlier calls. Use shared cache usage and referenced historical costs for totals.',
            'replay':read(folder/'audits/replay.json')}
    for split in ('validation','test'):
        if len({reports[s]['manifest']['dataset_hashes'][split] for s in strategies})!=1:
            raise RuntimeError('Shared held-out labels differ')
    # Same held-out pair and persona, different game: descriptive synthetic contrast.
    folder=ROOT/'runs/openai_active_agent'
    by_context=defaultdict(dict)
    for r in lines(folder/'dataset/test.jsonl'): by_context[r['context_id']][r['action']]=r
    blocks=defaultdict(list)
    solo_checks=[]
    partner_groups=defaultdict(list)
    for cid,actions in by_context.items():
        c=pool[cid]
        solo_checks.append({'context_id':cid,'personal_u':actions['personal']['behavior']['u'],
                            'independent_u':actions['independent']['behavior']['u'],
                            'agreement':actions['personal']['behavior']['u']==actions['independent']['behavior']['u']})
        trace=read(folder/'labels/contexts'/f'{cid}.json')['traces']
        linked=next(t for t in trace if t['action']=='linked')
        for role,d in linked['first_decisions'].items():
            other='v' if role=='u' else 'u'
            partner_groups[(c[role],c['g'],role)].append({'context_id':cid,'partner':c[other],
                'game':c['game']['name'],'decision':d['decision'],'preference_satisfaction':d['preference_satisfaction'],'reason':d['reason']})
        blocks[c['block_id']].append({'game':c['game']['name'],'context_id':cid,
            'linked_minus_independent':actions['linked']['y']-actions['independent']['y'],
            'linked_first_behavior':{r:d['decision'] for r,d in linked['first_decisions'].items()},
            'linked_reasons':{r:d['reason'] for r,d in linked['first_decisions'].items()}})
    contrasts=[]
    for block,cs in blocks.items():
        if len(cs)!=2: raise RuntimeError('Missing paired game contrast')
        contrast=abs(cs[0]['linked_minus_independent']-cs[1]['linked_minus_independent'])
        contrasts.append({'block_id':block,'games':cs,'absolute_delta_difference':contrast,
            'sign_flip':cs[0]['linked_minus_independent']*cs[1]['linked_minus_independent']<0,
            'behavior_changed':cs[0]['linked_first_behavior']!=cs[1]['linked_first_behavior']})
    contrasts.sort(key=lambda c:-c['absolute_delta_difference'])
    matched_partners=[{'user':key[0],'game_id':key[1],'role':key[2],'cases':cases,
        'decision_changed':len({c['decision'] for c in cases})>1,
        'preference_range':max(c['preference_satisfaction'] for c in cases)-min(c['preference_satisfaction'] for c in cases)}
        for key,cases in partner_groups.items() if len({c['partner'] for c in cases})>1]
    matched_partners.sort(key=lambda c:(-int(c['decision_changed']),-c['preference_range']))
    report={'status':'FORMAL_MEDIUM_COMPLETE','seed':17,'teacher':'gpt-6-luna','effort':'medium',
        'progress':state,'strategies':reports,'heldout_paired_game_contrasts':contrasts,
        'teacher_equivalent_solo_control':{'agreement':sum(x['agreement'] for x in solo_checks)/len(solo_checks),'contexts':solo_checks},
        'same_user_game_different_friend':matched_partners,
        'interpretation':'Frozen LLM synthetic decisions and hand-defined environment utility, not observed human outcomes or causal estimates.'}
    out=ROOT/'reports';out.mkdir(exist_ok=True)
    (out/'formal_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    text=['# Luna medium 正式实验结果','',
        '固定 seed17；正式拟合和推断使用 GPU。Luna 为 medium，教师数据生成后冻结，三种策略共用验证/测试标签。',
        '每种策略为384条训练、192条验证、192条测试动作标签；测试集32情境、16个好友对。以下衡量对合成教师/环境的拟合，不代表真人推荐收益。','',
        '| 选样策略 | 学生 | RMSE↓ | 情境最优动作命中↑ | 行为准确率↑ | 行为平衡准确率↑ | 约束推荐净收益↑ | 距教师最优差距↓ |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for strategy in strategies:
        for kind,m in reports[strategy]['results']['models'].items():
            b=m['behavior'];a=m['allocation']['milp']
            acc=f"{b['accuracy']:.3f}" if 'accuracy' in b else '不评估'
            balanced=f"{b['balanced_accuracy_observed_classes']:.3f}" if 'accuracy' in b else '不评估'
            text.append(f"| {strategy} | {kind} | {m['rmse']:.4f} | {m['context_top1']:.3f} | {acc} | {balanced} | {a['actual_total']:.4f} | {a['regret']:.4f} |")
    text+=['','## 教师与行为诊断','',f"测试集多数类恒定预测准确率：{reports['active_agent']['test_majority_accuracy']:.3f}。应同时查看平衡准确率和混淆矩阵，避免把类别不平衡当成个体模拟成功。",'']
    text.append(f"同一玩家在personal与independent两种单独曝光描述下的首回应一致率：{sum(x['agreement'] for x in solo_checks)/len(solo_checks):.3f}。两种描述都不提供对方画像；差异可能来自措辞或远端采样，不应解释为好友属性效应。")
    for s in strategies:
        q=reports[s]['teacher_quality'];cost=reports[s]['historical_cost']
        text.append(f"- {s}：首回应分布 {q['first_response_counts']}；该数据引用 {cost['total_calls_referenced']} 次历史请求、{cost['total_tokens_referenced']} tokens（包含跨策略缓存复用，不能累加作为实付）。")
    api=state['api']
    text+=['',f"传输故障显式恢复次数：{api['recovered_transport_failures']}；失败原请求仍保留{api['uncertain_failed_token_reservations']} tokens的保守预算预留。其实际服务端消耗未知，下述完成响应usage不包含这部分未知消耗。"]
    text+=['',f"medium 共享缓存实际完成 {api['completed_calls']} 次调用，输入 {api['input_tokens']}、输出 {api['output_tokens']}，共 {api['total_tokens']} tokens。此前low试跑另有20次、37707token。未按未核实单价换算金额。",'',
        '## 好友作为游戏属性的情境差异','',
        f"同一好友对跨两款游戏：{sum(c['behavior_changed'] for c in contrasts)}/{len(contrasts)} 对出现共同推荐首回应变化；{sum(c['sign_flip'] for c in contrasts)}/{len(contrasts)} 对的“共同推荐减独立推荐”合成收益差改变符号。这里同时包含游戏兴趣和预设结算的影响，不能解释为社交因果效应。",'']
    for c in contrasts[:3]:
        text.append(f"- 对照块 `{c['block_id']}`：")
        for g in c['games']:
            text.append(f"  - {g['game']}：收益差 {g['linked_minus_independent']:.4f}；首回应 {g['linked_first_behavior']}；理由 {g['linked_reasons']}")
    text+=['',f"更贴近核心立意的检查：测试集中有{len(matched_partners)}组同一用户、同一游戏、同一角色、不同好友的已观察情境，其中{sum(c['decision_changed'] for c in matched_partners)}组首回应类别发生变化。此处保持本人画像与游戏不变；仍可能混有远端采样噪声，不是确定的因果识别。"]
    for group in matched_partners[:2]:
        text.append(f"- 用户索引{group['user']}，{group['cases'][0]['game']}："+'；'.join(f"好友{c['partner']}→{c['decision']}，偏好评分{c['preference_satisfaction']:.2f}（{c['reason']}）" for c in group['cases']))
    text+=['','## 解释范围','',
        '- 仅固定一个种子，不报告跨种子显著性；API远端随机性通过冻结响应管理。',
        '- 选样策略比较使用相同块预算，规划器调用额外消耗token；独立报告成本。',
        '- LightGCN冻结；人物条件是可观测兴趣和假设画像，不是真实人格测量。',
        '- 这是熟悉用户上的未见好友对划分，不是冷用户/冷游戏测试；测试池22位用户均出现在训练候选池中。',
        '- 去玩家条件消融移除全部Z，包括兴趣、训练画像与用户嵌入，不能单独归因于假设人格。',
        '- 邀请接收人仅在被联系时计入行为评估；教师看到邀请者回应，学生预测未条件化于该未来历史。',
        '- linked首轮同步、第二轮按u再v依次更新，最终协商存在角色顺序效应。',
        '- 本轮实际规划短名单为max(12,8×3)=24；配置文件中未使用的planner_shortlist=12不是实际执行值。',
        '- P-TabM条件化隔离测试验证结构，不证明学到了真实人的决策。',
        '- 行为分类在当前实现中是辅助损失，早停按验证集收益误差选择检查点；它没有独立按行为平衡准确率选择模型。',
        '- 对照使用相同训练配置，但参数量不同（P-TabM约3.3万，拼接TabM约2万，MLP约1.7万），不是参数量严格匹配的架构因果消融。',
        '- “MILP”结果使用CUDA精确枚举同一二元约束问题，仅适用于本实验小市场。',
        '- 详细混淆矩阵、成本、检查点来源与缓存重放证据见同目录JSON及各run。','']
    (out/'正式实验结果.md').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps({'report':str(out/'正式实验结果.md'),'api':api},ensure_ascii=False))

if __name__=='__main__':main()
