import json,time,sqlite3,os
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from activeb.common import read_json,read_jsonl,write_json,write_jsonl,digest,file_hash,write_text
from activeb.teacher import CachedTeacher
from activeb.providers import ProviderError
from .data import verify,features
from .environment import settle

def config(project,provider,generate=False):
    c=read_json(project/'configs'/f'{provider}.json')
    return {**c,'cache_only':not generate,'allow_generate':generate,'allow_cloud':generate and provider!='fixture'}

def generate(project,provider,allow=False,limit=None,replay=False,offset=0):
    if provider=='openai' and allow and not os.environ.get('OPENAI_API_KEY'):
        raise RuntimeError('Missing API key: no request or budget reservation created')
    verify(project);contexts=read_jsonl(project/'data/contexts.jsonl')
    if offset<0 or (offset and not limit):raise ValueError('An offset requires a positive bounded batch limit')
    if limit:contexts=contexts[offset:offset+limit]
    teacher=CachedTeacher(config(project,provider,allow),project/'cache'/provider)
    out=project/'runs'/provider
    contract={'data_manifest':read_json(project/'data/manifest.json'),'teacher':teacher.fingerprint,
              'environment_source':file_hash(Path(__file__).parent/'environment.py'),'feature_source':file_hash(Path(__file__).parent/'data.py')}
    write_json(out/'generation_contract.json',contract,True)
    def one(c):
        path=out/'labels'/f"{c['context_id']}.json"
        if path.exists() and not replay:return read_json(path)
        trace=teacher.simulate(c,c['action'])
        result=settle(c,trace)
        row=features(c)|{'y':result['y'],'participation':result['participation'],'settlement':result,
                         'teacher_trace':trace,'label_source':teacher.label_source}
        write_json(path,row,True);return row
    result=[];failures=[]
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures={executor.submit(one,c):c for c in contexts}
        try:
            for future in as_completed(futures):
                try:result.append(future.result())
                except ProviderError as exc:
                    failures.append({'context_id':futures[future]['context_id'],'http_status':exc.status_code})
                    write_json(out/'generation_failures.json',failures)
                    # Complete unrelated work after isolated transient failures;
                    # do not retry them or continue through an authentication/outage storm.
                    if exc.status_code not in [None,408,429,500,502,503,504] or len(failures)>=5:raise
        except Exception:
            for f in futures:f.cancel()
            raise
    if failures:raise RuntimeError(f'{len(failures)} transient request failures retained; inspect generation_failures.json and explicitly recover them')
    byid={r['context_id']:r for r in result};rows=[byid[c['context_id']] for c in contexts]
    if not limit:
        for split in ['train','validation','test']:write_jsonl(out/'datasets'/f'{split}.jsonl',[r for r in rows if r['split']==split],True)
        write_json(out/'datasets/manifest.json',{s:file_hash(out/'datasets'/f'{s}.jsonl') for s in ['train','validation','test']},True)
    stats={'rows':len(rows),'new_calls':teacher.calls,'session_usage':teacher.metrics,'budget':teacher.budget_status(),
           'participation':dict(Counter(str(r['participation']) for r in rows)),
           'first_decisions':dict(Counter(d['decision'] for r in rows for d in r['teacher_trace']['first_decisions'].values()))}
    if replay and teacher.calls:raise ValueError('Replay made API calls')
    write_json(out/('replay.json' if replay else 'generation_status.json'),stats)
    return stats

def datasets(project,provider):
    path=project/'runs'/provider/'datasets'
    for split,sha in read_json(path/'manifest.json').items():
        if file_hash(path/f'{split}.jsonl')!=sha:raise ValueError('Label dataset changed')
    return [read_jsonl(path/f'{s}.jsonl') for s in ['train','validation','test']]

def train(project,provider):
    from .student import KINDS,fit
    tr,va,te=datasets(project,provider)
    metas={}
    for kind in KINDS:
        _,meta=fit(project,provider,kind,tr,va);metas[kind]=meta
        print(json.dumps({'stage':'trained','model':kind,'best_epoch':meta['best_epoch'],'parameters':meta['parameters']},ensure_ascii=False),flush=True)
    return metas

def metrics(rows,ys,ps):
    y=np.array([r['y'] for r in rows]);p=np.array([r['participation'] for r in rows]);ys=np.asarray(ys);ps=np.clip(np.asarray(ps),1e-7,1-1e-7)
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['block_id']].append(i)
    dr=[];dp=[];correct=[];regret=[];sign=[];friend_dr=[];friend_sign=[]
    for ids in groups.values():
        ids=sorted(ids,key=lambda i:['solo','friend_a','friend_b'].index(rows[i]['condition']))
        for a,b in [(1,0),(2,0),(1,2)]:
            i,j=ids[a],ids[b];dr.append((ys[i]-ys[j]-(y[i]-y[j]))**2);dp.append((ps[i]-ps[j]-(p[i]-p[j]))**2)
            if abs(y[i]-y[j])>1e-6:sign.append(int(np.sign(ys[i]-ys[j])==np.sign(y[i]-y[j])))
            if (a,b)==(1,2):
                friend_dr.append((ys[i]-ys[j]-(y[i]-y[j]))**2)
                if abs(y[i]-y[j])>=.10:friend_sign.append(int(np.sign(ys[i]-ys[j])==np.sign(y[i]-y[j])))
        pred=ids[int(np.argmax(ys[ids]))];mx=max(y[ids]);correct.append(int(y[pred]>=mx-1e-6));regret.append(float(mx-y[pred]))
    pred=ps>=.5
    recalls=[float((pred[p==v]==v).mean()) for v in [0,1] if (p==v).any()]
    return {'rmse':float(np.sqrt(np.mean((ys-y)**2))),'participation_brier':float(np.mean((ps-p)**2)),
      'participation_nll':float(-np.mean(p*np.log(ps)+(1-p)*np.log(1-ps))),
      'participation_accuracy':float((pred==p).mean()),'participation_balanced_accuracy':float(np.mean(recalls)),
      'rejection_recall':float((pred[p==0]==0).mean()) if (p==0).any() else None,
      'paired_reward_difference_rmse':float(np.sqrt(np.mean(dr))),'paired_probability_difference_rmse':float(np.sqrt(np.mean(dp))),
      'paired_reward_sign_accuracy':float(np.mean(sign)) if sign else None,
      'friend_a_b_difference_rmse':float(np.sqrt(np.mean(friend_dr))),
      'friend_a_b_sign_accuracy_at_least_point_one':float(np.mean(friend_sign)) if friend_sign else None,
      'friend_a_b_meaningful_difference_blocks':len(friend_sign),
      'matched_condition_top1':float(np.mean(correct)),'matched_condition_regret':float(np.mean(regret))}

def usage(project,provider):
    if provider.endswith('_verified'):provider=provider.removesuffix('_verified')
    path=project/'cache'/provider/'teacher.sqlite3'
    db=sqlite3.connect(path);calls=db.execute("SELECT status,payload FROM entries WHERE kind='call'").fetchall()
    totals=Counter();finish=Counter();models=Counter();failed=[]
    for status,payload in calls:
        data=json.loads(payload)
        if status=='complete':
            totals.update(data['response']['usage']);finish[data['response']['finish_reason']]+=1;models[data['response']['server_model']]+=1
        else:failed.append({'status':status,'http_status':data.get('http_status')})
    reservations=db.execute('SELECT status,COUNT(*),SUM(charged) FROM reservations GROUP BY status').fetchall()
    recovered=db.execute("SELECT COUNT(*) FROM entries WHERE kind='recovery'").fetchone()[0]
    unresolved=db.execute("SELECT COUNT(*) FROM entries c LEFT JOIN entries r ON r.kind='recovery' AND r.key=c.key WHERE c.kind='call' AND c.status='failed' AND r.key IS NULL").fetchone()[0];db.close()
    return {'total_http_attempts':len(calls),'successful_calls':sum(finish.values()),'known_usage':dict(totals),'finish_reasons':dict(finish),'server_models':dict(models),'failed_calls':failed,
            'recovered_failed_requests':recovered,'unresolved_failed_requests':unresolved,'reservations':reservations,
            'api_sampling_seed':'API has no seed parameter; seed17 controls local sampling/training. Frozen responses make replay deterministic.'}

def evaluate(project,provider):
    import torch
    from .student import KINDS,load,predict
    from .optimizer import allocate
    tr,va,te=datasets(project,provider);out=project/'runs'/provider;reports=project/'reports'/provider
    results={};all_preds={}
    for kind in KINDS:
        model=load(out/'models'/kind/'model.pt')
        _,_,_,warmup_seconds=predict(model,te)
        ys,ps,delta,seconds=predict(model,te)
        predrows=[r|{'prediction':y,'predicted_participation':p,'editor_delta_norm':d} for r,y,p,d in zip(te,ys,ps,delta)]
        topk=[]
        for u in sorted({r['u'] for r in predrows}):
            options=[r for r in predrows if r['u']==u]
            order=torch.argsort(torch.tensor([r['prediction'] for r in options],device='cuda'),descending=True,stable=True)[:3].tolist()
            topk.append({'user':u,'alternatives':[{k:options[i][k] for k in ['context_id','g','v','condition','prediction','predicted_participation','y']} for i in order]})
        write_json(reports/f'{kind}_top3.json',topk)
        result=metrics(te,ys,ps);result['inference_seconds']=seconds
        result['warmup_forward_seconds']=warmup_seconds
        result['inference_scope']='One CUDA forward after one warmup, with synchronization; excludes JSON IO, tensor construction and host-to-device transfer.'
        result['training']=read_json(out/'models'/kind/'complete.json')
        markets=defaultdict(list)
        for row in predrows:markets[row['market_id']].append(row)
        allocation={method:[allocate(rs,method=method) for rs in markets.values()] for method in ['exact','greedy']}
        result['allocation']={m:{'actual_net':sum(x['actual_total'] for x in items),'focal_actual_net':sum(x['focal_actual_total'] for x in items),'seconds':sum(x['seconds'] for x in items)} for m,items in allocation.items()}
        result['solo_delta_max']=max(d for r,d in zip(te,delta) if r['condition']=='solo')
        results[kind]=result;all_preds[kind]=predrows
        write_json(reports/f'{kind}_allocations.json',allocation)
        write_jsonl(reports/f'{kind}_predictions.jsonl',predrows)
    markets=defaultdict(list)
    for r in te:markets[r['market_id']].append(r)
    # Personal-only uses the SAME trained predictor but restricts candidates to solo.
    baseline={}
    for name,key,source,solo in [('oracle_all','y',te,False),('oracle_solo','y',te,True),
      ('editor_solo','prediction',all_preds['friend_editor'],True),('lightgcn_solo','interest',te,True)]:
        groups=defaultdict(list)
        for r in source:
            if solo and r['condition']!='solo':continue
            groups[r['market_id']].append(r|{'interest':r['Z_pre']['u']['interest']})
        sols=[allocate(rs,key=key) for rs in groups.values()]
        baseline[name]={'actual_net':sum(s['actual_total'] for s in sols),'focal_actual_net':sum(s['focal_actual_total'] for s in sols),'allocations':sols}
    paired=[];by=defaultdict(dict)
    for r in te:by[r['block_id']][r['condition']]=r
    for bid,rows in by.items():
        for cond in ['friend_a','friend_b']:
            so=rows['solo'];jo=rows[cond]
            paired.append({'block_id':bid,'condition':cond,'focal_user_net_gain':jo['settlement']['individual_net']['u']-so['settlement']['individual_net']['u'],
              'total_net_difference':jo['y']-so['y'],'participation_difference':jo['participation']-so['participation'],
              'solo_net':so['y'],'joint_net':jo['y']})
    data_stats={s:{'rows':len(rs),'blocks':len({r['block_id'] for r in rs}),'focal_users':len({r['u'] for r in rs}),
        'by_condition':{c:{'n':sum(r['condition']==c for r in rs),'participation_rate':float(np.mean([r['participation'] for r in rs if r['condition']==c]))} for c in ['solo','friend_a','friend_b']}} for s,rs in [('train',tr),('validation',va),('test',te)]}
    changes={'matched_test_blocks':len(by),'friend_a_b_participation_changes':sum(rs['friend_a']['participation']!=rs['friend_b']['participation'] for rs in by.values()),
      'mean_focal_user_net_gain':float(np.mean([p['focal_user_net_gain'] for p in paired])),
      'mean_total_net_difference':float(np.mean([p['total_net_difference'] for p in paired]))}
    result={'seed':17,'provider':provider,'data':data_stats,'models':results,'baselines':baseline,'paired_findings':changes,'api':usage(project,provider)}
    write_json(reports/'results.json',result);write_json(reports/'paired_comparisons.json',paired)
    lines=['# TogetherPlay 好友作为游戏属性：正式实验记录','',f'数据来源：{provider}；固定本地随机种子 17。结果是模拟反馈，不是真实用户测量。',
      '本表是官方模式核验子集。' if provider.endswith('_verified') else '本表保留原始用户标签代理候选；包含已知模式标签噪声，不能作为已核验模式的主结果。','',
      '| 模型 | 净收益 RMSE ↓ | 成局 Brier ↓ | 未参与召回 ↑ | 成对差值 RMSE ↓ | 条件 Top-1 ↑ | 分配净收益 ↑ | 参数量 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in results.items():
        recall='NA' if r['rejection_recall'] is None else f"{r['rejection_recall']:.3f}"
        lines.append(f"| {name} | {r['rmse']:.4f} | {r['participation_brier']:.4f} | {recall} | {r['paired_reward_difference_rmse']:.4f} | {r['matched_condition_top1']:.3f} | {r['allocation']['exact']['actual_net']:.4f} | {r['training']['parameters']} |")
    lines+=['','## 有好友与无好友',f"测试集 {len(by)} 个完整配对组合；A/B 更换好友改变成局结果的组合数：{changes['friend_a_b_participation_changes']}。",
      f"目标用户的平均净增益：{changes['mean_focal_user_net_gain']:.4f}；总净收益差：{changes['mean_total_net_difference']:.4f}。两者口径不同，不能混称社交增益。",'',
      '\n'.join(f"- {name}：分配净收益 {b['actual_net']:.4f}" for name,b in baseline.items()),'',
      '## 解释边界','好友编辑器是本项目的结构设计；未宣称已有实验证明优于全部对照。TabM 为独立 BatchEnsemble 实现，非官方包。',
      '仅一次模拟反馈实现；模型预测的是模拟分布下的期望，不是实测成功率。拒绝、协商和未成局均保留，不人工平衡标签。',
      '单种子、单一 LLM、标签代理及假想难度/分工限制外推；验证集用于早停，测试集不参与调参。',
      'SQL/JOIN、集合交集、稀疏交互、LightGCN 与 Top-K 构成课程大数据技术链；本机实验不声称为分布式集群。',
      '已核验子集由官方 Single-player 与 Multi-player/Co-op 类别筛选；原始代理集保留用户标签噪声。官方类别也不能保证所有游戏恰好支持两人或统一难度/分工设定。另报同游戏 A/B 好友差异及 Co-op 标签子集。',
      '总净收益已经包含未成局损失，排序不再乘一次成局概率。全局分配按参与人数和用户容量约束，空选项收益为零。','',
      '## API 记录',json.dumps(result['api'],ensure_ascii=False,indent=2)]
    write_text(reports/'实验报告.md','\n'.join(lines)+'\n')
    return {k:result[k] for k in ['paired_findings','api']}|{'model_metrics':{k:{m:v[m] for m in ['rmse','participation_brier','matched_condition_top1']} for k,v in results.items()}}
