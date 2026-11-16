"""Build a results section directly from frozen evidence, without model calls."""
import json
from pathlib import Path
import pandas as pd

S = Path(__file__).resolve().parents[1]


def main():
    read = lambda p: json.loads((S / p).read_text(encoding='utf-8'))
    assert read('results/completion.json')['completed_runs'] == 81
    assert read('results/joint_semantic/completion.json')['status'] == 'PASS'
    summary = pd.read_csv(S/'results/summary_by_seed.csv', keep_default_na=False)
    primary = summary[(summary.family=='coordination') & (summary.regime=='B') & (summary.risk==0)]
    labels = [('tabm8','original','base','TabM · 原反馈'),('tabm8','mixed','base','TabM · 混合反馈'),
              ('pair_cross','mixed','base','显式交互 · 混合'),('token_attention','mixed','base','Token注意力 · 混合'),
              ('tabm8','mixed','social','TabM · 好友图增强'),('tabm8','mixed','shuffled_social','TabM · 随机图对照')]
    text = ['## 已执行结果：83次固定种子GPU拟合与两组辅助检索',
            '', '主矩阵81/81完成，文本接入联合评分2/2完成，均为seed17、CUDA正式运行。主矩阵146项配对比较齐全；83次拟合的角色交换误差均为0，保存的正式分配无人员冲突或曝光预算违规。',
            '', '### 主任务：游戏—玩伴联合推荐', '',
            '以下为coordination机制、B测试好友分区、80个市场、风险系数0。每人净收益按总模拟期望净收益/总roster人次计算。双人覆盖是计划分配到双人动作的玩家占比，不是邀请接受率或成功共同游玩率。', '',
            '| 配置 | 每人净收益 | 双人分配覆盖 | 候选RMSE | 参数 |', '|---|---:|---:|---:|---:|']
    for model, condition, graph, label in labels:
        r = primary[(primary.model==model)&(primary.condition==condition)&(primary.graph==graph)].iloc[0]
        text.append(f'| {label} | {r.net_per_user:.6f} | {r.joint_assignment_user_fraction:.2%} | {r.rmse:.6f} | {int(r.parameters):,} |')
    text += ['', '在B测试好友分区、risk=0下，本轮新增交互/注意力在八种机制上均未超过相同mixed条件下的TabM。对TabM，混合反馈相对原反馈只在complement/conflict两个机制出现正增益；真实好友特征相对无图也只在fixed/complement两个机制出现正增益。这说明当前初筛没有支持“替换成更复杂结构即可普遍更好”的结论。展示保留新结构作为可运行的研究模块，默认mixed TabM是预先固定的工程展示条件，不是宣称它获胜。']
    r0 = primary[(primary.model=='tabm8')&(primary.condition=='mixed')&(primary.graph=='base')].iloc[0]
    r1 = summary[(summary.family=='coordination')&(summary.regime=='B')&(summary.risk==1)&(summary.model=='tabm8')&(summary.condition=='mixed')&(summary.graph=='base')].iloc[0]
    text += ['', f'风险取舍示例：λ从0到1，模拟期望净收益为负的选中动作由{int(r0.negative_selected_actions)}降至{int(r1.negative_selected_actions)}，每人净收益由{r0.net_per_user:.6f}变为{r1.net_per_user:.6f}。这适合展示谨慎程度如何改变安排，不能称为已校准的风险保证。',
             '', '### 语义内容实际接入联合评分', '',
             '冻结MiniLM的384维游戏文本向量经固定17的GPU高斯投影与归一化变为32维，追加到游戏特征。对照为同维随机游戏向量；两者使用同一TabM结构、相同mixed监督及验证/测试市场。下表并非冷游戏联合推荐实验，既有协同特征仍保留；严格冷游戏机制测试在下一小节。', '',
             '| 游戏特征 | 每人净收益 | 双人分配覆盖 | 参数 |','|---|---:|---:|---:|']
    joint = pd.read_csv(S/'results/joint_semantic/summary.csv')
    for r in joint[joint.regime=='B'].itertuples():
        text.append(f'| {dict(base="原特征",semantic32="原特征+语义32维",random32="原特征+随机32维")[r.variant]} | {r.net_per_user:.6f} | {r.joint_assignment_user_fraction:.2%} | {int(r.parameters):,} |')
    text += ['', '语义追加没有提高主任务收益，与同维随机对照的差异也不足以支持明确收益主张。这是完整保留的负结果。可能原因包括代理世界奖励已由已有类别/属性信号充分定义、通用文本表示与协同体验目标不一致、简单投影与拼接不足；这些是待验证解释，不能当作本轮已证实原因。',
             '', '### 真实游玩数据上的辅助结果', '',
             '好友图检索冻结原LightGCN嵌入，仅使用训练好友边做CUDA传播。α只在validation选定，随后冻结并测试；基础模型重算与历史Recall/NDCG最大绝对差小于1e-15。', '',
             '| 表征 | 验证选择α | Test Recall@20 | Test NDCG@20 |','|---|---:|---:|---:|']
    graph = pd.read_csv(S/'results/real_graph/test_metrics.csv')
    for r in graph.itertuples():
        text.append(f'| {r.graph} | {r.alpha:g} | {r.recall20:.6f} | {r.ndcg20:.6f} |')
    text += ['', '真实图取得小幅辅助检索提高，随机图也有微小变化；不做跨种子显著性或真实联合体验改善主张。所有4,372名用户沿用相同owned-catalog候选与稳定tie规则。',
             '', '冷游戏辅助实验预先固定3,408款cold games，画像中删除全部cold交互，仅使用warm游戏的训练正例。3,744名合格用户包含16,466条cold测试正例。主口径在完整合格owned候选中检索冷正例；另存cold-only诊断，避免小候选池抬高指标。', '',
             '| 表征 | Cold Recall@20（mixed候选） | Cold NDCG@20 | 表征维度 |','|---|---:|---:|---:|']
    for method in ['random','genres','minilm','tags','tfidf']:
        r=read(f'results/semantic_coldstart/{method}_result.json')
        assert r['device']=='cuda' and r['seed']==17
        m=r['metrics']['cold_positive_mixed_catalog']
        text.append(f'| {method} | {m["recall20"]:.6f} | {m["ndcg20"]:.6f} | {r["dimensions"]} |')
    text += ['', 'MiniLM优于随机向量和六类genre表示，但未超过tags与TF-IDF。不同方法维数、预训练成本与信息表示不同，这是一组实用内容基线比较，不是严格容量匹配的纯架构归因。通用文本模型不必自动胜过本域的词项/标签信号；当前不把MiniLM描述为已验证的最佳替换模块。',
             '', '### 演示与复现验证', '',
             '离线沙盘展示六个按编号选定的B市场，支持五种已实际运行的评分模块。锁定玩家后可锁游戏换玩伴、锁玩伴换游戏；候选过滤只帮助查看，不强行改变全局分配。预算和风险滑块重放GPU预测；非冻结参数属于交互探索。', '',
             '导出核对30组默认选择与保存的GPU实验结果一致。JS/Python分配及候选筛选的进一步检查见results/demo_export_logic_validation.json。内置浏览器访问本地预览连接超时，错误页又受URL策略限制，未完成真实浏览器视觉布局验收；没有将逻辑验证冒充视觉验收。HTML已自包含，可在本地浏览器打开。', '',
             '单种子、单模拟世界、市场间重复用户、合成反馈及真实随机留出而非时间留出共同限定结论范围。全部原始结果、负结果与历史协议留存；没有上线效果或论文级新颖性证明。']
    result='\n'.join(text)
    report=S/'研究总报告.md'
    current=report.read_text(encoding='utf-8')
    marker='<!-- EXECUTED_RESULTS -->'
    assert marker in current
    report.write_text(current.replace(marker,result),encoding='utf-8')
    (S/'results/执行结果摘要.md').write_text(result,encoding='utf-8')
    print('Verified evidence inserted into report: 83 CUDA fits, graph and 5 content methods.')


if __name__=='__main__':
    main()
