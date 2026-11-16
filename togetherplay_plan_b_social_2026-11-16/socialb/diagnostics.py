"""Predetermined slice checks and transparent protocol sensitivity; no API calls."""
from collections import defaultdict,Counter
import numpy as np
from activeb.common import read_json,read_jsonl,write_json,write_text
from .optimizer import allocate

def run(project,provider='openai'):
    from .pipeline import metrics
    report=project/'reports'/provider;result=read_json(report/'results.json')
    contexts={c['context_id']:c for c in read_jsonl(project/'data/contexts.jsonl')}
    test=read_jsonl(project/'runs'/provider/'datasets/test.jsonl')
    coop_blocks={r['block_id'] for r in test if any(tag in contexts[r['context_id']]['game']['tags'].lower() for tag in ['co-op','co op'])}
    slices={};personal=[]
    for kind in result['models']:
        rs=read_jsonl(report/f'{kind}_predictions.jsonl')
        subset=[r for r in rs if r['block_id'] in coop_blocks]
        slices[kind]={'cooperative_tag_blocks':len(coop_blocks),'all_friend_a_b_difference_rmse':result['models'][kind]['friend_a_b_difference_rmse'],
          'cooperative_tag_metrics':metrics(subset,[r['prediction'] for r in subset],[r['predicted_participation'] for r in subset]) if subset else None}
    preds=read_jsonl(report/'friend_editor_predictions.jsonl');markets=defaultdict(list)
    prediction_by_id={r['context_id']:r for r in preds}
    for r in preds:markets[r['market_id']].append(r)
    selected={m:set(allocate(rs)['selected_ids']) for m,rs in markets.items()}
    sensitivity=[]
    for outside in [.25,.35,.45]:
        for scale in [.5,1.,1.5]:
            modified=[]
            for r in preds:
                costs=(.025 if r['condition']=='solo' else .062)*scale
                ss=r['settlement']['expected_satisfaction']
                net=sum(x-outside for x in ss.values()) if r['participation'] else 0.
                modified.append(r|{'y':net-costs})
            ms=defaultdict(list)
            for r in modified:ms[r['market_id']].append(r)
            # Re-score saved predictions' selected actions, without pretending that
            # the predictor was retrained for the changed reward definition.
            sensitivity.append({'outside':outside,'cost_scale':scale,
              'fixed_editor_policy_actual_net':sum(r['y'] for m,rs in ms.items() for r in rs if r['context_id'] in selected[m]),
              'oracle_all_net':sum(allocate(rs,key='y')['actual_total'] for rs in ms.values()),
              'oracle_solo_net':sum(allocate([r for r in rs if r['condition']=='solo'],key='y')['actual_total'] for rs in ms.values())})
    grouped=defaultdict(dict)
    for r in test:grouped[r['block_id']][r['condition']]=r
    examples=[]
    for bid,rs in grouped.items():
        a,b=rs['friend_a'],rs['friend_b'];c=contexts[a['context_id']]
        examples.append({'block_id':bid,'game':c['game']['name'],'u':a['u'],
          'a':{'v':a['v'],'participation':a['participation'],'net':a['y'],'focal_net':a['settlement']['individual_net']['u'],'decisions':a['teacher_trace']['final_decisions']},
          'b':{'v':b['v'],'participation':b['participation'],'net':b['y'],'focal_net':b['settlement']['individual_net']['u'],'decisions':b['teacher_trace']['final_decisions']},
          'absolute_net_difference':abs(a['y']-b['y'])})
        for label,row in [('a',a),('b',b)]:
            prediction=prediction_by_id[row['context_id']]
            examples[-1][label]['student_prediction']={k:prediction[k] for k in ['prediction','predicted_participation','editor_delta_norm']}
    examples.sort(key=lambda e:(-e['absolute_net_difference'],e['block_id']))
    allrows=[]
    for split in ['train','validation','test']:allrows+=read_jsonl(project/'runs'/provider/'datasets'/f'{split}.jsonl')
    response_counts={c:dict(Counter(d['decision'] for r in allrows if r['condition']==c for d in r['teacher_trace']['final_decisions'])) for c in ['solo','friend_a','friend_b']}
    data={'tag_slices':slices,'sensitivity':sensitivity,'largest_illustrative_examples':examples[:6],
          'example_selection':'Six largest absolute A/B net differences, illustrative only; all test cases remain in main metrics.',
          'final_response_counts':response_counts,'no_new_api_calls':True}
    write_json(report/'diagnostics.json',data)
    models=result['models'];editor=models['friend_editor'];concat=models['concat_tabm'];nofriend=models['editor_no_friend']
    best_rmse=min(models,key=lambda k:models[k]['rmse']);best_top=max(models,key=lambda k:models[k]['matched_condition_top1'])
    best_alloc=max(models,key=lambda k:models[k]['allocation']['exact']['actual_net'])
    nt=result['data']['test']
    lines=['# 结论与技术取舍','',f"本次测试：{nt['rows']} 条情境、{nt['blocks']} 个完整独玩/A/B 对照组、{nt['focal_users']} 名未见模拟标签的目标用户。",
      '这是官方模式核验后的主对照。' if provider.endswith('_verified') else '这是保留用户标签噪声的原始代理对照；已核验主结果另见 openai_verified。',
      f"RMSE 最好：{best_rmse}（{models[best_rmse]['rmse']:.4f}）；条件选择 Top-1 最高：{best_top}（{models[best_top]['matched_condition_top1']:.1%}）；资源分配净收益最高：{best_alloc}（{models[best_alloc]['allocation']['exact']['actual_net']:.4f}）。",'',
      f"完整好友编辑器 RMSE {editor['rmse']:.4f}，直接拼接 TabM 为 {concat['rmse']:.4f}。完整模型参数 {editor['training']['parameters']}，FiLM 对照参数 {models['ptabm_film']['training']['parameters']}。",'',
      f"最贴合主线的同游戏 A/B 好友差值 RMSE：编辑器 {editor['friend_a_b_difference_rmse']:.4f}；不看好友 {nofriend['friend_a_b_difference_rmse']:.4f}。",
      f"完整模型与去掉配对损失的对照：条件 Top-1 {editor['matched_condition_top1']:.1%} vs {models['editor_no_pair']['matched_condition_top1']:.1%}；差值 RMSE {editor['paired_reward_difference_rmse']:.4f} vs {models['editor_no_pair']['paired_reward_difference_rmse']:.4f}。",'',
      '## 有好友与无好友',
      f"在相同接触人数预算下，编辑器的社交联合分配净收益为 {editor['allocation']['exact']['actual_net']:.4f}，仅允许独玩的同模型对照为 {result['baselines']['editor_solo']['actual_net']:.4f}。这比较的是模拟群体总净值。",
      f"只计算同一批目标用户本人的净值，社交分配为 {editor['allocation']['exact']['focal_actual_net']:.4f}，仅独玩为 {result['baselines']['editor_solo']['focal_actual_net']:.4f}。群体指标会受到额外参与好友的人数影响，这里单独核对本人是否获益。",
      f"配对样本中目标用户个人净增益均值为 {result['paired_findings']['mean_focal_user_net_gain']:.4f}，更换 A/B 好友导致成局结果变化的组合为 {result['paired_findings']['friend_a_b_participation_changes']}/{nt['blocks']}。",
      '不能将双人总收益增加直接称为本人体验提升，也不预设有好友一定更好。','',
      f'分配总值是 {len(markets)} 个独立小市场的结果求和，容量约束在各市场内生效；不是一次覆盖所有人的全局排班。全候选 oracle 包含独玩候选，其上界不低于独玩 oracle 是可行集包含关系，不能单独证明模型创新。','',
      '## 当前问题',
      '1. Steam 用户标签有假阳性。已补查全部实验游戏的官方类别，主对照只保留两种模式都可确认的配对组；原始代理结果单列。类别核验仍不能验证两人组队、难度和分工词汇适用于所有游戏。',
      '2. 反馈来自单一模型的假想玩家，并且每情境只缓存一次，没有真实用户或重复生成方差。局部差异也可能包含 LLM 生成噪声。',
      f"3. 本对照训练只有 {result['data']['train']['rows']} 条模拟标签；大底库提供兴趣和资格，不能把它说成百万条真实联合反馈。测试分配只涵盖 {len(markets)} 个小市场。",
      '4. 0.35 外部选项和成本为人工协议值；附有 9 组无需重新请求 LLM 的敏感性重算。固定策略没有针对重设收益重新训练。',
      '5. 编辑器与配对损失是否值得保留要看对照，不能因故事更好就声称全部指标领先。',
      '', '## 可演示的技术亮点',
      '同一游戏换一个好友，编辑器改变游戏的内部情境表示；独玩残差严格归零。成局概率和群体净收益分别预测，解释“喜欢它”和“约得成”不同。SQL 关系表与集合交集从 293 万拥有记录中产生真实好友候选，LightGCN 负责兴趣，离线模拟负责补反馈，GPU 小模型负责批量排序。',
      '',f'另见 diagnostics.json：{len(coop_blocks)} 个 Co-op 标签测试组、9 组成本敏感性、按预先声明规则选出的 6 个最大 A/B 差异例子。']
    write_text(report/'结论与建议.md','\n'.join(lines)+'\n')
    return {'best_rmse':best_rmse,'best_top1':best_top,'best_allocation':best_alloc,'coop_blocks':len(coop_blocks)}
