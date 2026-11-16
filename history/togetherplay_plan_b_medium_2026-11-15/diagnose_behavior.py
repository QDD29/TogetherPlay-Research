"""Exploratory train-prior decision correction after primary experiments.

Fixed rule argmax(log p - log training prior), no hyperparameter search and no
retraining. Corrected scores are a cost-sensitive decision rule, NOT calibrated
real-world probabilities. Primary metrics and allocations remain untouched.
"""
from pathlib import Path
import json
import run
import torch
from activeb.pipeline import load_dataset,strip_labels
from activeb.student import load_student,predict_student
from activeb.common import read_json,write_json,file_hash

ROOT=Path(__file__).resolve().parent
STRATEGIES=('active_agent','active_score','random')
KINDS=('ptabm','tabm','mlp')
if not all((ROOT/'runs'/f'openai_{s}'/'results/summary.json').exists() for s in STRATEGIES):
    raise RuntimeError('Primary comparisons must be complete first')
if not torch.cuda.is_available():raise RuntimeError('Formal diagnostic requires CUDA')

def collect(rows,predictions):
    ys=[];ps=[]
    for row,p in zip(rows,predictions):
        if (row['context_id'],row['action'])!=(p['context_id'],p['action']):raise RuntimeError('Alignment')
        for role in ('u','v'):
            if row['behavior_mask'][role]:
                ys.append(row['behavior'][role]);ps.append(p['behavior_probabilities'][role])
    return torch.tensor(ys,device='cuda'),torch.tensor(ps,device='cuda')

def score(y,decision):
    counts=torch.bincount(y,minlength=3)
    matrix=torch.bincount(y*3+decision,minlength=9).reshape(3,3)
    recall=matrix.diag()/counts.clamp_min(1)
    return {'n':len(y),'accuracy':float((y==decision).float().mean()),
        'balanced_accuracy_observed_classes':float(recall[counts>0].mean()),
        'class_recall_accept_reject_counteroffer':recall.tolist(),
        'predicted_counts':torch.bincount(decision,minlength=3).tolist(),'confusion':matrix.tolist()}

records=[]
for strategy in STRATEGIES:
    folder=ROOT/'runs'/f'openai_{strategy}'
    ds,manifest=load_dataset(folder)
    train_labels=torch.tensor([r['behavior'][role] for r in ds['train'] for role in ('u','v') if r['behavior_mask'][role]],device='cuda')
    counts=torch.bincount(train_labels,minlength=3)
    prior=counts/counts.sum()
    for kind in KINDS:
        model=load_student(folder/'models'/kind,'cuda',False)
        record={'strategy':strategy,'model':kind,'seed':17,'device':'cuda','rule':'argmax(log(p)-log(training_prior)); exponent fixed to 1',
            'train_counts':counts.tolist(),'train_prior':prior.tolist(),'checkpoint_sha256':file_hash(folder/'models'/kind/'best.pt'),
            'exploratory_after_primary_all_accept_observation':True,'test_used_to_fit_rule':False,
            'new_api_calls':0,'new_model_fits':0,'scores_are_calibrated_probabilities':False,'splits':{}}
        for split in ('validation','test'):
            preds,timing=predict_student(model,[strip_labels(r) for r in ds[split]],repeats=1)
            y,p=collect(ds[split],preds)
            adjusted=p.clamp_min(1e-8).log()-prior.clamp_min(1e-8).log()
            adjusted[:,counts==0]=-torch.inf
            record['splits'][split]={'original':score(y,p.argmax(1)),'train_prior_rule':score(y,adjusted.argmax(1))}
        records.append(record)
        del model
out=ROOT/'reports'
write_json(out/'behavior_prior_diagnostic.json',records)
text=['# 行为头的训练先验校正诊断','',
      '主实验完成后追加的探索性诊断：主动Agent组的P-TabM、拼接TabM和MLP在测试集均只选择接受，因此检查原始概率是否仍包含少数类信息。',
      '固定使用 argmax(log p − log 训练类别频率)，不搜索阈值、不重训、不调用LLM、不修改主实验结果。训练/验证/测试划分不变，GPU、seed17。校正后的分数是成本敏感的判别规则，不代表校准后的真实选择概率，也不改变收益头或推荐分配。','',
      '| 选样策略 | 模型 | 原准确率 | 校正准确率 | 原平衡准确率 | 校正平衡准确率 | 校正后预测数：接受/拒绝/协商 |',
      '|---|---|---:|---:|---:|---:|---|']
for r in records:
    a=r['splits']['test']['original'];b=r['splits']['test']['train_prior_rule']
    text.append(f"| {r['strategy']} | {r['model']} | {a['accuracy']:.3f} | {b['accuracy']:.3f} | {a['balanced_accuracy_observed_classes']:.3f} | {b['balanced_accuracy_observed_classes']:.3f} | {b['predicted_counts']} |")
text+=['','只能据此判断概率是否含有可用的类别区分信息，不能将更均衡的输出直接视为更真实的人格模拟。验证集与测试集的完整混淆矩阵见JSON。','']
(out/'行为头诊断.md').write_text('\n'.join(text),encoding='utf-8')
print(json.dumps({'status':'EXPLORATORY_DIAGNOSTIC_COMPLETE','models':len(records),'api_calls':0,'new_fits':0,'device':'cuda'}))
