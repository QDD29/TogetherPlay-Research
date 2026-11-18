"""Read-only diagnosis of the frozen v1 scorer's candidate support shift.

Only writes audit/distribution_shift_diagnostic.json. Input probes mutate local
arrays, never saved features, checkpoints, predictions, or evaluation results.
"""
import csv
import hashlib
import json
import math
import time
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from togetherplay.models import build_model

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
START = time.perf_counter()
ACTION_NAMES = ['none', 'personal', 'invite_u', 'invite_v', 'independent', 'linked']

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def readj(path):
    return json.loads(path.read_text())

config = readj(ROOT/'configs/cpu_rebuild.json')
selection = readj(ROOT/'audit/selection_coordination.json')
f = np.load(ROOT/'data/observable_features.npz')
users, games = f['users'], f['games']
gs = np.load(ROOT/'data/train_features.npz')['game_stats']
D_U, D_G = users.shape[1], games.shape[1]
D = 2*D_U+D_G+6+9
MP = 2*D_U+32
NOOP = 2*D_U+D_G
paths = [ROOT/'configs/cpu_rebuild.json', ROOT/'src/togetherplay/simulator.py', ROOT/'src/togetherplay/experiment.py', ROOT/'src/togetherplay/models.py', ROOT/'src/togetherplay/factorized.py', ROOT/'src/togetherplay/allocation.py', ROOT/'data/observable_features.npz', ROOT/'data/train_features.npz', ROOT/'audit/all_models_frozen_before_test.json', ROOT/'audit/selection_coordination.json', ROOT/'results/prediction_metrics.csv', ROOT/'results/main_comparison.csv', ROOT/'results/paired_contrasts.csv']
paths += [ROOT/r['checkpoint'] for r in selection['models'].values()]
paths += sorted((ROOT/'data/simulation').glob('*/training.npz'))
paths += sorted((ROOT/'data/simulation').glob('*/validation.npz'))
primary_archives = sorted((ROOT/'results/predictions').glob('coordination_*.npz'))
paths += primary_archives
paths = sorted(set(paths))
before = {str(p.relative_to(ROOT)):sha(p) for p in paths}

def features(c):
    return np.column_stack([users[c['u']], users[c['v']], games[c['g']], np.eye(6,dtype=np.float32)[c['a']], c['context']]).astype(np.float32)

def name(i):
    stats = ['log_train_positive_count','mean_log_train_minutes','log_owned_game_count','train_coop_fraction','train_competitive_fraction','train_difficult_fraction']
    genres = ['Action','Strategy','RPG','Simulation','Sports','Casual']
    ust = ['role_0_noisy','role_1_noisy','role_2_noisy','skill_noisy','pace_noisy','social_noisy']
    gst = ['multiplayer_tag_proxy','coop_tag','competitive_tag','singleplayer_tag','log_reviews','review_score','log_price','train_popularity','difficult_tag','casual_tag']
    for role,lo in [('u',0),('v',D_U)]:
        if lo<=i<lo+D_U:
            j=i-lo
            if j<32:return f'{role}.lightgcn[{j}]'
            if j<38:return f'{role}.{stats[j-32]}'
            if j<44:return f'{role}.genre_profile.{genres[j-38]}'
            return f'{role}.{ust[j-44]}'
    j=i-2*D_U
    if j<D_G:
        if j<32:return f'game.lightgcn[{j}]'
        if j<42:return f'game.{gst[j-32]}'
        if j<48:return f'game.genre.{genres[j-42]}'
        return f'game.{["need_0_noisy","need_1_noisy","need_2_noisy","difficulty_noisy","sync_noisy","requires_two"][j-48]}'
    if j<D_G+6:return f'action.{ACTION_NAMES[j-D_G]}'
    return f'context.{["availability_u","availability_v","interest_u","interest_v","pair_interest","sin_slot","cos_slot","duration","crowding"][j-D_G-6]}'

train_z = np.load(ROOT/'data/simulation/coordination/training.npz')
val_z = np.load(ROOT/'data/simulation/coordination/validation.npz')
mask = train_z['feedback_complete']
xtrain = features(train_z)[mask]
xval = features(val_z)
train_mean = xtrain.mean(0, dtype=np.float64)
train_std = xtrain.std(0, dtype=np.float64)
train_min, train_max = xtrain.min(0), xtrain.max(0)
ck = torch.load(ROOT/selection['models']['tabm8']['checkpoint'], map_location='cpu', weights_only=True)
mean = ck['state_dict']['input_mean'].numpy()
scale = ck['state_dict']['input_scale'].numpy()
constant = np.flatnonzero(train_std<1e-8)
near = np.flatnonzero((train_std>=1e-8)&(train_std<.01))

coverage=[]
for family in config['families']:
    for split in ['training','validation']:
        z=np.load(ROOT/f'data/simulation/{family}/{split}.npz')
        keep=z['feedback_complete'] if split=='training' else np.ones(len(z['a']),bool)
        a=z['a'][keep];mp=gs[z['g'][keep],0]
        coverage.append(dict(family=family,split=split,total_records=len(z['a']),used_records=int(keep.sum()),multiplayer_counts={str(int(k)):int(v) for k,v in zip(*np.unique(mp,return_counts=True))},action_counts={ACTION_NAMES[int(k)]:int(v) for k,v in zip(*np.unique(a,return_counts=True))}))

def newstat():return [0,0.,0.,0.,0.,0.,float('inf'),float('-inf'),0.]
def accumulate(s,p,y):
    if len(y)==0:return
    p=np.asarray(p,dtype=np.float64);y=np.asarray(y,dtype=np.float64);e=p-y
    s[0]+=len(y);s[1]+=float(np.square(e).sum());s[2]+=float(np.abs(e).sum());s[3]+=float(e.sum());s[4]+=float(p.sum());s[5]+=float(y.sum());s[6]=min(s[6],float(p.min()));s[7]=max(s[7],float(p.max()));s[8]=max(s[8],float(np.abs(e).max()))
def finish(s):
    n=s[0]
    if n==0:return {'n':0}
    return dict(n=n,sse=s[1],rmse=math.sqrt(s[1]/n),mae=s[2]/n,bias=s[3]/n,prediction_mean=s[4]/n,truth_mean=s[5]/n,prediction_min=s[6],prediction_max=s[7],max_abs_error=s[8])

stats=defaultdict(newstat);counts=Counter();select_counts=Counter();selected_stats=defaultdict(newstat)
shift={r:dict(n=0,raw_min=np.full(D,np.inf),raw_max=np.full(D,-np.inf),max_abs_z=np.zeros(D),abs_z_gt_10=np.zeros(D,dtype=np.int64),abs_z_gt_20=np.zeros(D,dtype=np.int64),outside_training_range=np.zeros(D,dtype=np.int64)) for r in ['A','B']}
probe_inputs={r:[] for r in ['A','B']};probe_truth={r:[] for r in ['A','B']};probe_saved={r:defaultdict(list) for r in ['A','B']}
candidate_breakdown=[]
for path in primary_archives:
    z=np.load(path);regime=path.stem.split('_')[1]
    a=z['a'];mp=gs[z['g'],0].astype(int);active=a>0;y=z['expected'];x=features(z)
    counts[(regime,'markets')]+=1;counts[(regime,'roster_user_opportunities')]+=len(z['roster'])
    for ai in range(6):
        for flag in [0,1]:
            counts[(regime,ai,flag)]+=int(((a==ai)&(mp==flag)).sum())
    sx=shift[regime];xa=x[active];zz=np.abs((xa-mean)/scale)
    sx['n']+=len(xa);sx['raw_min']=np.minimum(sx['raw_min'],xa.min(0));sx['raw_max']=np.maximum(sx['raw_max'],xa.max(0));sx['max_abs_z']=np.maximum(sx['max_abs_z'],zz.max(0));sx['abs_z_gt_10']+=(zz>10).sum(0);sx['abs_z_gt_20']+=(zz>20).sum(0);sx['outside_training_range']+=((xa<train_min)|(xa>train_max)).sum(0)
    nonmp=active&(mp==0)
    probe_inputs[regime].append(x[nonmp]);probe_truth[regime].append(y[nonmp])
    groups={'active':active,'multiplayer_active':active&(mp==1),'non_multiplayer_active':nonmp,'joint':a>=2}
    for ai in range(6):
        for flag in [0,1]:groups[f'a{ai}_{ACTION_NAMES[ai]}_mp{flag}']=(a==ai)&(mp==flag)
    for m in selection['models']:
        p=z['pred_'+m]
        for g,idx in groups.items():accumulate(stats[(regime,m,g)],p[idx],y[idx])
        probe_saved[regime][m].append(p[nonmp])
        selected=z['selected_'+m]
        for flag in [0,1]:
            idx=selected[mp[selected]==flag]
            select_counts[(regime,m,flag)]+=len(idx)
            accumulate(selected_stats[(regime,m,flag)],p[idx],y[idx])
print('Saved predictions and input coverage read',flush=True)

grouped_errors=[]
for (regime,m,g),s in stats.items():
    item=dict(regime=regime,model=m,group=g,**finish(s))
    if g in ['multiplayer_active','non_multiplayer_active']:
        total=stats[(regime,m,'active')]
        item['fraction_of_active_rows']=s[0]/total[0]
        item['fraction_of_active_sse']=s[1]/total[1]
    grouped_errors.append(item)
for r in ['A','B']:
    for ai in range(6):
        for flag in [0,1]:candidate_breakdown.append(dict(regime=r,action=ai,action_name=ACTION_NAMES[ai],multiplayer=flag,n=counts[(r,ai,flag)]))
selected_errors=[dict(regime=r,model=m,multiplayer=flag,**finish(s)) for (r,m,flag),s in selected_stats.items()]

normalization=[]
for i in np.unique(np.concatenate([constant,near])):
    row=dict(index=int(i),name=name(i),training_mean=float(train_mean[i]),training_std=float(train_std[i]),training_min=float(train_min[i]),training_max=float(train_max[i]),stored_mean=float(mean[i]),stored_scale=float(scale[i]),is_constant=bool(i in constant),validation_min=float(xval[:,i].min()),validation_max=float(xval[:,i].max()),validation_max_abs_z=float(np.abs((xval[:,i]-mean[i])/scale[i]).max()))
    for r in ['A','B']:
        ss=shift[r];row['market_'+r]={k:(int(v[i]) if np.issubdtype(v.dtype,np.integer) else float(v[i])) for k,v in ss.items() if k!='n'}
    normalization.append(row)
top_shift=[]
for r,ss in shift.items():
    for i in np.argsort(-ss['max_abs_z'])[:15]:
        top_shift.append(dict(regime=r,index=int(i),name=name(i),training_std=float(train_std[i]),stored_scale=float(scale[i]),max_abs_z=float(ss['max_abs_z'][i]),abs_z_gt_10=int(ss['abs_z_gt_10'][i]),abs_z_gt_20=int(ss['abs_z_gt_20'][i]),outside_training_range=int(ss['outside_training_range'][i]),n_active=ss['n']))

def predict(m,x):
    if not isinstance(m,torch.nn.Module):return m.predict(x).astype(np.float32)
    ys=[]
    with torch.inference_mode():
        for st in range(0,len(x),2048):ys.append(m(torch.from_numpy(np.ascontiguousarray(x[st:st+2048]))).numpy())
    return np.concatenate(ys)

for r in ['A','B']:
    probe_inputs[r]=np.concatenate(probe_inputs[r]);probe_truth[r]=np.concatenate(probe_truth[r])
    probe_saved[r]={m:np.concatenate(ps) for m,ps in probe_saved[r].items()}
probes=[];gradient_checks=[]
for model,rec in selection['models'].items():
    path=ROOT/rec['checkpoint']
    if path.suffix=='.joblib':m=joblib.load(path);checkpoint=None
    else:
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        m=build_model(**checkpoint['config']);m.load_state_dict(checkpoint['state_dict']);m.eval()
    for r in ['A','B']:
        x=probe_inputs[r];y=probe_truth[r]
        p0=predict(m,x)
        x_probe=x.copy();x_probe[:,MP]=mean[MP]
        p1=predict(m,x_probe)
        s0=newstat();s1=newstat();accumulate(s0,p0,y);accumulate(s1,p1,y)
        total=stats[(r,model,'active')];old_nonmp=stats[(r,model,'non_multiplayer_active')]
        probes.append(dict(regime=r,model=model,n=len(y),intervention='Input-only diagnostic: replace multiplayer column 132 with its training constant 1; keep all other input columns, weights and original expected targets fixed.',not_a_new_model_result=True,replay_max_abs_diff_from_saved=float(np.abs(p0-probe_saved[r][model]).max()),original_nonmp=finish(s0),probe_nonmp=finish(s1),max_abs_prediction_change=float(np.abs(p1-p0).max()),mean_prediction_change=float(np.mean(p1-p0,dtype=np.float64)),hypothetical_active_rmse=math.sqrt((total[1]-old_nonmp[1]+s1[1])/total[0])))
    if isinstance(m,torch.nn.Module):
        m.zero_grad(set_to_none=True)
        xb=torch.from_numpy(xtrain[:512]);yb=torch.from_numpy(train_z['label'][mask][:512]);wb=torch.from_numpy(train_z['weight'][mask][:512])
        loss=m.loss(xb,yb,wb);loss.backward()
        grads=[]
        for n,p in m.named_parameters():
            if p.ndim==2 and p.shape[-1]==D:
                grads.append(dict(parameter=n,mp_gradient_max=float(p.grad[:,MP].abs().max()) if p.grad is not None else None,noop_gradient_max=float(p.grad[:,NOOP].abs().max()) if p.grad is not None else None,mp_weight_norm=float(p.detach()[:,MP].norm())))
        g=dict(model=model,probe_batch_rows=512,full_training_mp_normalized_max_abs=float(np.abs((xtrain[:,MP]-mean[MP])/scale[MP]).max()),constant_column_gradients=grads)
        if model in ['plain_mlp','symmetric_mlp','tabm1_width48','tabm8','tabm16']:
            torch.manual_seed(checkpoint['seed']);initial=build_model(**checkpoint['config'])
            initial_params=dict(initial.named_parameters());steps=math.ceil(len(xtrain)/rec['training_spec']['batch_size'])*checkpoint['selected_epoch']
            comparisons=[]
            for n,p in m.named_parameters():
                if p.ndim==2 and p.shape[-1]==D:
                    init=initial_params[n].detach()[:,MP].clone()
                    for _ in range(steps):init.mul_(1-rec['training_spec']['lr']*1e-4)
                    comparisons.append(dict(parameter=n,selected_epoch=checkpoint['selected_epoch'],optimizer_steps=steps,max_abs_difference_from_decay_only_initialization=float((p.detach()[:,MP]-init).abs().max())))
            g['initialization_comparison']=comparisons
        gradient_checks.append(g)
print('Local input probes and zero-gradient checks complete',flush=True)

# Replay validation candidate generation for coverage only; no training, no writes.
from togetherplay.data import Dataset
from togetherplay.simulator import World, market_candidates
d=Dataset();w=World(d,config);validation_market_counts=Counter()
for i in range(config['market']['validation_markets']):
    c,roster=market_candidates(d,w,'validation',40000+i,config['market'])
    mp=gs[c['g'],0];a=c['a']
    validation_market_counts['markets']+=1
    validation_market_counts['active_rows']+=int((a>0).sum())
    validation_market_counts['nonmp_active_rows']+=int(((a>0)&(mp==0)).sum())
    validation_market_counts['nonmp_personal_rows']+=int(((a==1)&(mp==0)).sum())

after={str(p.relative_to(ROOT)):sha(p) for p in paths}
unchanged=(before==after)
assert unchanged, 'A frozen input changed concurrently; do not present this as stable-input diagnosis.'
get=lambda regime,model,group:finish(stats[(regime,model,group)])
out=dict(
    status='CONFIRMED',generated_utc=datetime.now(timezone.utc).isoformat(),scope='Post-test diagnostic of frozen 2026-11-04-cpu-rebuild-v1. No frozen artifact, trained model, stored prediction, selected action, or reported result is changed.',
    primary_family='coordination',primary_regime='B',threads=1,
    findings_zh=[
        '所有机制的训练与逐行预测验证样本都来自好友共同多人游戏；个人动作只是这些游戏的个人替代。市场候选额外加入全部合法已拥有游戏，包含非多人游戏。',
        '训练第 132 列 game.multiplayer_tag_proxy 恒为 1，标准化均值为 1、尺度夹到 0.01。非多人个人候选被映射为 z=-100，训练中从未出现。',
        '第 154 列 action.none 也恒定；测试 no-op 的原始网络输入会有类似外推，但最终所有方法均显式把 no-op 预测设为 0，且预测指标仅计 a>0，因此它不是当前 active RMSE 的原因。',
        '近恒定列仅为双方 Sports 兴趣占比（42、92）；另记录其极值。只中和第 132 列的输入探针可在其余输入完全不变下检验主要异常来源。',
        'TabM8 与 K1 width48 在非多人个人候选上的预测偏差方向相反，说明不能把分支消融的整市场收益差都归因于集成改善。',
        '归类：首先是训练/逐行验证对部署候选的覆盖缺口，同时暴露了对零方差特征缺少屏蔽或稳定处理的预处理与验证设计缺陷。不是 TabM 前向公式、成员交换或因子化计算错误的证据。'
    ],
    conclusion_zh='应保留 v1 冻结成果并标明该失败模式；若修复，另开明确的新版本，冻结修复协议后在未使用的新随机测试流上验证。当前测试已经用于诊断，不能将对同一批测试的输入探针或修复重测作为未见测试成绩。',
    feature_layout=dict(user_dim=D_U,game_dim=D_G,input_dim=D,multiplayer_column=MP,no_op_column=NOOP),
    normalization_recomputed=dict(training_rows=len(xtrain),validation_rows=len(xval),mean_max_difference_float32=float(np.max(np.abs(xtrain.mean(0)-mean))),scale_max_difference_float32=float(np.max(np.abs(np.maximum(xtrain.std(0),.01)-scale))),constant_columns=constant.tolist(),near_constant_columns_std_below_0_01=near.tolist()),
    coverage_by_family=coverage,problem_columns=normalization,largest_market_standardized_coordinates=top_shift,
    primary_candidate_counts=candidate_breakdown,primary_grouped_prediction_errors=grouped_errors,primary_saved_selected_action_errors=selected_errors,
    input_only_probes=probes,constant_column_gradient_and_initialization_checks=gradient_checks,
    validation_market_support=dict(validation_market_counts),
    primary_summary=dict(tabm8_all=get('B','tabm8','active'),tabm8_multiplayer=get('B','tabm8','multiplayer_active'),tabm8_nonmp=get('B','tabm8','non_multiplayer_active'),tabm8_nonmp_sse_fraction=stats[('B','tabm8','non_multiplayer_active')][1]/stats[('B','tabm8','active')][1],k1_width48_all=get('B','tabm1_width48','active'),k1_width48_nonmp=get('B','tabm1_width48','non_multiplayer_active'),k1_width48_nonmp_sse_fraction=stats[('B','tabm1_width48','non_multiplayer_active')][1]/stats[('B','tabm1_width48','active')][1],nonmp_active_fraction=stats[('B','tabm8','non_multiplayer_active')][0]/stats[('B','tabm8','active')][0]),
    repair_design_zh=[
        '先冻结 v1 的代码、配置、权重、预测和结论；将本诊断列为事后发现，不覆盖原结果。',
        '新版本让训练和逐行验证都覆盖最终市场合法个人游戏及联合动作，覆盖与重采样比例预先固定；保持所有基线同样的可观察输入、反馈、候选、预算和调参权限。',
        '所有神经方法采用同一训练期拟合的零方差特征屏蔽/移除规则，或预先声明的稳定编码；只把零方差 scale 改为 1 可降低放大，但仍留下无训练信号的随机方向，不能当成完整解决。',
        '零方差屏蔽本身不能补足非多人游戏的内容/嵌入支持；需同步补训练覆盖和分组验证，不能只修单一标记后宣布完成。',
        '依据完整候选分布的验证指标选训练轮次和配置，并在验证阶段记录动作 × 多人标记的误差、标准化极值与覆盖。',
        '将修复方案、种子和新测试流编号在评估前写定；新流不得从已检查市场继续择优。新流仍是同模拟世界的条件验证，若世界/用户/底座未改变不得宣称独立现实泛化。',
        '重跑受影响的全部神经基线与参数匹配/分支控制；另测新模型因子化等价性及冷/热性能，不能沿用不同权重的旧效率结论。',
        '保留至少多次独立初始化/训练重复，并明确固定底座与全流水线种子的区别；不能用市场 bootstrap 代替训练种子。'
    ],
    source_code_evidence=dict(training_candidate_support='src/togetherplay/simulator.py: training_candidates selects d.shared_games(pair) for every action, including personal alternatives.',market_candidate_support='src/togetherplay/simulator.py: market_candidates initially samples d.owned_games(u), then adds joint-game personal alternatives.',normalization='src/togetherplay/experiment.py: fit_one mean=x.mean(0); scale=np.maximum(x.std(0),.01).',normalization_forward='src/togetherplay/models.py: UtilityScorer.normalize returns (x-input_mean)/input_scale without constant-column mask.',no_op_override='src/togetherplay/experiment.py: run_evaluation sets predictions[a==0]=0; prediction metrics use a>0.'),
    integrity=dict(checked_files=len(paths),frozen_input_sha256_before=before,all_checked_files_unchanged=unchanged,only_project_file_written='audit/distribution_shift_diagnostic.json'),
    elapsed_seconds=time.perf_counter()-START
)
target=ROOT/'audit/distribution_shift_diagnostic.json'
if target.exists():
    target=ROOT/'audit/reruns/distribution_shift_diagnostic.json'
    target.parent.mkdir(parents=True,exist_ok=True)
out['integrity']['only_project_file_written']=str(target.relative_to(ROOT))
target.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print(json.dumps({'status':out['status'],'output':str(target),'primary_summary':out['primary_summary'],'probe_summary':[dict(regime=r['regime'],model=r['model'],original_rmse=r['original_nonmp']['rmse'],probe_rmse=r['probe_nonmp']['rmse'],hypothetical_active_rmse=r['hypothetical_active_rmse'],max_abs_prediction_change=r['max_abs_prediction_change']) for r in probes if r['regime']=='B' and r['model'] in ['tabm8','tabm1_width48','plain_mlp','hgb']],'validation_market_counts':dict(validation_market_counts),'integrity':unchanged,'seconds':out['elapsed_seconds']},ensure_ascii=False,indent=2),flush=True)

# 检查训练与使用时的数据差异
