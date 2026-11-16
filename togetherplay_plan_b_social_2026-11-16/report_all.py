"""Rebuild all reports from fixed checkpoints and labels. No model fitting/API."""
import json,argparse,re
import numpy as np
import run as bootstrap
from socialb.pipeline import evaluate
from socialb.diagnostics import run as diagnose
from activeb.common import read_json,read_jsonl,write_text,write_json

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cached',action='store_true');args=parser.parse_args()
    project=bootstrap.PROJECT
    if not args.cached:
        for provider in ['fixture','fixture_verified','openai','openai_verified']:
            evaluate(project,provider);d=diagnose(project,provider)
            print(json.dumps({'reported':provider,**d}),flush=True)
    principal=read_json(project/'reports/openai_verified/results.json')
    raw=read_json(project/'reports/openai/results.json')
    summary=read_json(project/'runs/openai_verified/cohort_summary.json')
    models=principal['models'];e=models['friend_editor'];api=principal['api']
    tr=read_jsonl(project/'runs/openai_verified/datasets/train.jsonl');prior=float(np.mean([r['participation'] for r in tr]))
    heads={}
    for kind in models:
        rows=read_jsonl(project/'reports/openai_verified'/f'{kind}_predictions.jsonl')
        y=np.array([r['participation'] for r in rows]);ps=np.array([r['predicted_participation'] for r in rows]);pos=ps[y==1];neg=ps[y==0]
        heads[kind]={'n':len(rows),'nonparticipation_count':int((y==0).sum()),'training_positive_prior':prior,
          'constant_prior_test_brier':float(np.mean((y-prior)**2)),
          'auc':float(np.mean(pos[:,None]>neg)+.5*np.mean(pos[:,None]==neg)) if len(pos) and len(neg) else None,
          'predicted_positive_at_half':int((ps>=.5).sum()),'probability_min':float(ps.min()),'probability_max':float(ps.max()),
          'note':'Post-result diagnostic only; no threshold tuning or model changes. Nonparticipation includes refusal and unresolved joint agreement.'}
    write_json(project/'reports/openai_verified/probability_head_diagnostic.json',heads)
    eh=heads['friend_editor']
    head_note=f"主测试共 {eh['n']} 条，其中 {eh['nonparticipation_count']} 条未参与。六模型在 0.5 阈值下全部预测参与，未参与召回均为 0。完整编辑器 AUC {eh['auc']:.3f}，Brier {e['participation_brier']:.4f}，训练集常数先验的 Brier 为 {eh['constant_prior_test_brier']:.4f}。当前成局头尚不足以充当可靠筛选器，不能把多数类准确率当成进步；未根据测试结果重新调阈值或模型。"
    detail_path=project/'reports/openai_verified/结论与建议.md';marker='## 成局头补充诊断'
    write_text(detail_path,detail_path.read_text(encoding='utf-8').split(marker)[0].rstrip()+'\n\n'+marker+'\n\n'+head_note+'\n')
    lines=['# TogetherPlay 本轮实现与主实验结果','',
      '主线：把具体好友作为游戏的情境属性。链路已实现：关系表/索引 JOIN 与集合核验 → LightGCN 兴趣表示 → 固定画像和独玩/A/B 配对 → 离线玩家模拟 → 游戏属性编辑器与双头 TabM → Top-K 与资源分配。','',
      f"正式生成 1,080 条情境。经官方模式类别 JOIN 后，主集 {summary['retained_rows']} 条，训练/验证/测试为 480/114/102，测试含 34 个完整匹配组。原始代理集另行保留，未按结果挑选样本。",'',
      '## 主对照：官方模式核验集',
      '| 模型 | 净收益 RMSE ↓ | 条件 Top-1 ↑ | A/B 差值 RMSE ↓ | 成局 Brier ↓ | 未参与召回 ↑ | 分配总净值 ↑ |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in models.items():
        rr='NA' if r['rejection_recall'] is None else f"{r['rejection_recall']:.1%}"
        lines.append(f"| {name} | {r['rmse']:.4f} | {r['matched_condition_top1']:.1%} | {r['friend_a_b_difference_rmse']:.4f} | {r['participation_brier']:.4f} | {rr} | {r['allocation']['exact']['actual_net']:.4f} |")
    lines+=['',f"完整编辑器 {e['training']['parameters']:,} 参数，旧式 FiLM 对照 {models['ptabm_film']['training']['parameters']:,} 参数；部署只加载其中一个模型。",
      '所有训练使用 RTX 5070 Ti、seed17。配对训练、早停与配置按预先设定执行，没有看测试成绩后调参数。','',
      '## 有好友与无好友的口径',
      f"完整编辑器的联合分配群体净值为 {e['allocation']['exact']['actual_net']:.4f}，仅独玩的同模型对照为 {principal['baselines']['editor_solo']['actual_net']:.4f}。",
      f"只看相同目标用户本人，分别为 {e['allocation']['exact']['focal_actual_net']:.4f} 与 {principal['baselines']['editor_solo']['focal_actual_net']:.4f}；额外好友的人数收益不能冒充本人体验增益。",
      f"主测试中，更换 A/B 好友改变成局结果的组合为 {principal['paired_findings']['friend_a_b_participation_changes']}/34。个体配对净增益均值为 {principal['paired_findings']['mean_focal_user_net_gain']:.4f}，并非有好友就必然更好。",'',
      '## API 与复现记录',
      f"gpt-6-luna / medium：{api['successful_calls']:,} 次成功请求，已知 {api['known_usage']['total_tokens']:,} token。{api['recovered_failed_requests']} 个传输失败已恢复，未解决请求 {api['unresolved_failed_requests']}。失败原请求仍保留 258,048 token 的保守预留，其服务器实际费用未知，不把预留当作已知消耗。",
      '1,080 条完整缓存已做零新调用回放。官方核验子集直接复用相同反馈，没有重新生成。两套正式对照共 12 个 GPU 模型，fixture 的 12 个模型只用于核验链路，不计入正式结论。',
      '原始 Plan B 的 1,331 个文件与旧 medium 版本的 743 个文件已做不变性校验，原 ZIP 保留。','',
      '## 当前限制',
      head_note,
      '这是单一 LLM、单次冻结反馈的模拟研究，不是真人偏好或真实成局率验证。官方类别只核验模式，不验证所有游戏恰好支持两人及统一难度/分工。数据清洗使可比较性更强，但主训练仅 480 条模拟反馈，不能因底库有 293 万拥有记录就把反馈量说成百万级。',
      '模型可能在不同指标上各有优劣；编辑器和配对损失的贡献必须看消融，不能只凭名称宣称更强。详细诊断、案例和成本敏感性见 openai_verified/结论与建议.md 与 diagnostics.json。']
    write_text(project/'reports/主结果汇总.md','\n'.join(lines)+'\n')
    write_json(project/'reports/summary.json',{'principal':principal,'raw_cohort_comparison':{k:{n:v[n] for n in ['rmse','matched_condition_top1','friend_a_b_difference_rmse']} for k,v in raw['models'].items()}})
    for path in (project/'reports').rglob('*.md'):
        text=path.read_text(encoding='utf-8').replace('拒绝召回','未参与召回')
        text=re.sub(r'(?m)^(#{1,6} .+)\n(?!\n)',r'\1\n\n',text)
        write_text(path,text)
    print(json.dumps({'primary_rows':summary['retained_rows'],'models':{k:{n:v[n] for n in ['rmse','matched_condition_top1','friend_a_b_difference_rmse','rejection_recall']} for k,v in models.items()}},ensure_ascii=False))

if __name__=='__main__':main()
