#!/usr/bin/env python3
"""Create the standalone frontier validation report from saved results."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    path = ROOT / name
    if not path.exists():
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def table(headers, values):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                     '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                    ['| ' + ' | '.join(map(str, r)) + ' |' for r in values])


def comparison(prefix):
    metrics = {r['method']: r for r in rows(prefix + '/main_comparison.csv')
               if r['family'] == 'coordination' and r['regime'] == 'B'}
    errors = {r['model']: r for r in rows(prefix + '/prediction_metrics.csv')
              if r['family'] == 'coordination' and r['regime'] == 'B'}
    names = ['plain_mlp', 'symmetric_mlp', 'tabm1', 'tabm4', 'tabm8', 'tabm16',
             'independent_ensemble', 'hgb', 'personal_only', 'fixed_partner',
             'milp', 'original_tabm8', 'tabm1_width48', 'symmetric_mlp_width48']
    return table(['方法', '期望净效用/用户机会', 'MAE', 'RMSE'], [
        [name, f"{float(metrics[name]['expected_net_per_user']):.6f}",
         f"{float(errors[name]['mae']):.6f}" if name in errors else '不适用',
         f"{float(errors[name]['rmse']):.6f}" if name in errors else '不适用']
        for name in names if name in metrics]) if metrics else '尚未完成实际运行；不填推测数值。'


def contrast_table(prefix):
    rr = [r for r in rows(prefix + '/paired_contrasts.csv')
          if r['family'] == 'coordination' and r['regime'] == 'B']
    return table(['TabM8相对基线', '绝对差', '相对差', '配对95%区间'], [
        [r['baseline'], f"{float(r['difference']):+.6f}",
         f"{float(r['relative_percent']):+.2f}%" if r.get('relative_percent') else '不适用',
         f"[{float(r['ci_low']):+.6f}, {float(r['ci_high']):+.6f}]"] for r in rr]) if rr else '尚无补充配对结果。'


def performance_table(prefix):
    rr = rows(prefix + '/scoring.csv')
    return table(['候选数', '批大小', '模式', '评分中位秒', '普通/当前耗时', '峰值RSS MiB'], [
        [r['candidate_count'], r['batch_size'], r['mode'], f"{float(r['median_seconds']):.4f}",
         f"{float(r['speedup_vs_ordinary']):.3f}", f"{float(r['peak_rss_mib']):.2f}"] for r in rr]) if rr else '尚无该检查点的完整计时。'


def recommendation_table(prefix):
    rr = rows(prefix + '/recommendation.csv')
    return table(['批大小', '模式', '市场数', '完整流程中位秒', '普通/当前耗时', '峰值RSS MiB'], [
        [r['batch_size'], r['mode'], r['market_count'], f"{float(r['median_batch_seconds']):.4f}",
         f"{float(r['speedup_vs_ordinary']):.3f}", f"{float(r['peak_rss_mib']):.2f}"] for r in rr]) if rr else '尚无完整推荐计时。'


def main():
    text = f'''# 前沿创新验证报告：TabM式联合评分与因子化推理

任务日期：2026-11-04。全部实际训练和计时使用CPU，未使用GPU。

## 一、结论与证据边界

本次确实实现并运行了参数共享多分支联合评分，以及保持语义的首层实体投影缓存。它们分别回答“如何预测共同活动动作效用”和“如何避免候选中的重复实体计算”。新工程可以逐候选回放，但不意味着每项增强都提高效果或效率。

原V1实验发现了训练常数列外推缺陷：非多人个人候选在标准化后出现-100，而相应权重从未获得数据梯度。因此原V1的分支差异和部分效用优势不能全部归因于TabM架构。原结果保留；唯一一次guard修复以独立目录、冻结协议和新事件流记录。这个补充是事后工程验证，不取代原主测试，也不是新世界、新用户的独立盲测。

## 二、论文已有方法与项目适配

| 来源/设计 | 论文或已有方法贡献 | 本项目实际实现 | 不能宣称的内容 |
| --- | --- | --- | --- |
| TabM，ICLR 2025 | 通过参数高效集成提升结构化数据上的MLP表现 | 共享隐藏矩阵W、分支输入r/输出s/偏置、分支回归头；逐分支损失后平均 | 完整复现原论文全部特征编码、数据集和最优超参数 |
| BatchEnsemble形式 | 共享主权重和分支调制 | 真实独立分支预测、梯度和参数计数 | 几个独立MLP改名为TabM |
| InferF，SIGMOD 2026录用名单可核实 | 面向多表模型推理的关系计算优化 | 固定网络第一仿射层分块投影和缓存 | 完整InferF系统、查询优化器、Velox或论文加速比 |
| LightGCN | 用户—物品图上的线性邻居传播与层聚合 | 32维、两层、BPR训练，严格训练图 | 采用图模型就必然超过简单协同基线 |
| 项目适配 | 不是上述论文原实验任务 | 真好友多玩伴选择、六动作、角色交换、同游戏个人回退、预算及用户冲突 | 已由真实共同游玩满意度验证 |

主要研究来源均为一手材料：

- TabM会议页：https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html
- TabM作者仓库：https://github.com/yandex-research/tabm
- InferF预印本：https://arxiv.org/abs/2511.20489
- SIGMOD 2026官方录用名单：https://2026.sigmod.org/sigmod_papers.shtml
- LightGCN论文：https://arxiv.org/abs/2002.02126

15项前沿比较见 `literature/literature_matrix.csv`。这是重新核实的矩阵，不是失踪25项旧矩阵。未实现的关系Transformer、时序扩散、基础模型、因果/离线策略等路线逐项注明，不把文献阅读写成工程实现。

## 三、为什么适合本项目

共同活动候选含两名玩家、游戏、动作和活动条件，天然构成结构化特征。普通MLP可表示它们的交互，但小规模、有缺失的合成反馈下，容量和训练随机性都可能影响预测。TabM的动机是在共享主要参数的同时保留多个预测分支；这里采用动作增量净效用回归，避免把额外多任务监督混入与旧基线的比较。

交换玩家时，两个用户块、邀请动作2/3、双方可用性和兴趣分数一起交换。对称评分为两种原始表示分别标准化、预测后的平均；总活动价值具有该表示不变性，但双方体验不被强迫相等。普通MLP、对称MLP、独立集成、HGB都读同一169维可观察输入。

候选展开的计算动机不同：同一个玩家或游戏出现在大量好友—游戏—动作组合中。首层线性映射可以严格写为W_u x_u + W_v x_v + W_g x_g + W_a x_a + W_c x_context + b。实体项预投影缓存，上下文项保留逐候选计算，相加后才执行ReLU和后续网络。这里减少的是重复首层算术，不是消除所有后续非线性，也不会凭空提升预测效果。

## 四、实现与公平对照

主场景比较普通MLP、等价角色对称MLP、TabM 1/4/8/16分支、参数量接近的四个独立MLP集成以及HGB。各模型共享反馈样本、输入和曝光预算；主场景每类模型评估两个预设配置：神经网络采用width/lr配对，HGB采用最大叶子数/学习率配对，均用验证好友市场选择并在测试前冻结。主TabM8含14,080参数；普通/对称MLP含20,161，独立集成13,684，TabM16含17,744。

超参数选择后的主模型宽度可能不同，因此另外保存固定宽度48的K=1和对称MLP对照。这两项在正式测试前从已训练检查点中加入，不是见测试后再训练。固定宽度和学习率仍不能消除V1恒定特征问题，因此分支归因还须看修复补充。

所有联合可单独游玩游戏都补齐对应个人候选；个人限制和动态玩伴策略看到相同游戏机会。邀请占用双方冲突名额但曝光成本为1，双侧动作曝光成本为2，协议明确而非暗中给联合策略额外预算。null机制仍有参与和动作成本差异，不等同于严格加性控制；额外20个真实好友小市场强制双人价值等于两个个人之和、资源也相同，最优效用差精确为0。

## 五、V1原冻结实验结果

口径：coordination/B，80个市场，实际2,541个队列用户机会；效用是模拟期望增量净效用，MAE/RMSE只统计a>0的候选。

{comparison('results')}

{contrast_table('results')}

V1 TabM8相对普通MLP效用正向，但预测RMSE更差；HGB在八机制×A/B全部16个条件上效用更高。不能把推荐效用差称为预测准确率改善，也不能只展示最有利的一个指标。TabM16在主测试表现更好，也未据此替换验证选定的TabM8。

## 六、缺陷定位与唯一一次修复验证

训练反馈及逐行预测验证只覆盖共同多人游戏，导致列132多人标记始终为1、列154不推荐指示始终为0。测试补入的非多人个人候选，使列132标准化为-100；相关权重等于初值仅经AdamW衰减后的值。TabM8的非多人个人候选只占10.91%，却贡献96.20%的平方误差，说明某些消融差异主要受到无训练支持的任意外推影响。

guard从训练有效样本及其角色交换同时识别零方差列，要求归一化后为零，再将所有神经网络首层相应权重置零。独立集成处理每个成员，TabM处理共享矩阵，HGB保留原模型并核验预测不变。模型其余参数、原选定分支及分配策略均不改变；原训练/预测验证输出必须在容差内不变。

策略验证市场本来含非多人个人候选，guard可能改变这些验证市场的预测及决策。因此“训练/逐行预测验证不变”不等于“全部验证结果不变”。保留原策略是为了审计固定系统的修复效果，不表示这就是经重新验证选优的最佳guard系统。

新的候选活动seed固定为A=150000+i、B=160000+i；执行随机流固定为180000加机制/划分/市场偏移。协议在生成补充测试前保存，八机制全部报告，不挑选有利种子。原TabM8与guard在同一新候选池上配对比较；不能直接用V1旧市场与新市场的差值估计修复效应。

{comparison('results/constant_guard')}

{contrast_table('results/constant_guard')}

guard TabM8相对HGB的主场景点差约+1.03%，95%区间为[-0.00000770, 0.00176103]并跨过0，因此不宣称可靠优于HGB。点估计高于同输入MLP与较少分支配置，是这次固定模型、固定世界补充研究中的探索性结果。

修复消除了常数列的任意外推，但训练个人反馈仍只来自多人游戏；游戏内容/嵌入的更广泛分布变化仍然存在。上述结果是固定模拟世界和已训练模型下的补充证据，不是多种子稳健性结论。

## 七、因子化数值与性能

普通路径实际分块拼接输入并执行同一模型；因子化路径读取相同实体表和候选上下文。两者数值均为CPU FP32，按相同批大小比较，冷缓存计入构建，热缓存单列初次构建成本。每个性能单元在新进程运行三次，避免不同算法共享上一个进程的内存高水位。

原V1检查点最大绝对误差5.96e-8，288次决策比较一致。三种候选规模由验证候选整行有放回重采样，保留真实索引和原活动条件；百万规模不等于百万独特真实候选。评分阶段计时不含共同的模型/表加载，完整推荐另含真实好友候选生成、评分和贪心分配。

### 7.1 V1全部评分单元

{performance_table('results/performance')}

该表保留慢于普通路径的条件。缓存约62.77MiB、实体表约7.86MiB；首层算术减少会增加缓存读取和内存占用，是否获益取决于批大小、BLAS计算效率及缓存条件。百万候选批8192的热缓存约1.287倍，但峰值RSS由565.75增至608.11MiB，不能写成内存节约。

### 7.2 guard检查点的独立性能运行

修复检查点的性能不借用原检查点数字。若下表有结果，其来源是一次独立、完整、同条件运行；若尚无结果，明确未验证。

{performance_table('results/constant_guard_performance')}

修复版24个好友市场的完整候选构建、评分和分配结果如下：

{recommendation_table('results/constant_guard_performance')}

此次修复检查点独立性能运行已完成，数值最大误差5.96e-8，288次候选池与决策比对全部一致。100万候选、批8192的热缓存评分为1.881倍，峰值RSS从566.50MiB增至631.42MiB；但**完整推荐两种批大小的热缓存均更慢**（0.784倍/0.951倍），冷缓存也未取得加速。因此这里验证的是明确工作负载下的评分计算收益，不能宣称修复后的完整系统提速。

三次重复的部分单元波动较大。尤其不能挑出10,000候选、批1024的4.606倍而忽略同规模批8192仅0.458倍；也不能将V1的正向完整流程数字转移到本次修复模型。原始三次时延和每次决策比对完整保留在对应 `inference_benchmark.json`。GPU、混合精度和8GB显存占用均未实测。

## 八、创新价值、负向结果与下一步证据需求

可支撑的适配贡献是：把真实好友的多玩伴候选、六种推荐动作和公平个人回退接入同一净效用模型；为角色交换和邀请方向定义可测试的不变性；为结构化候选实现首层精确缓存，并同时检查数值、最终分配、冷/热时延和内存；对发现的训练覆盖缺陷保留原证据并提供确定性修复。

这些是课程项目的具体方法和工程适配，不是声称首次提出TabM、BatchEnsemble或关系推理因子化。没有实现的可选关系上下文模块不计为新实验；原1.55%没有重新核验。

负向证据同样构成结论：本次LightGCN落后SVD；原V1 TabM8预测误差受缺陷严重影响；HGB在原全部16个条件更强；因子化在部分规模更慢且占用更多内存。模拟效用正向不证明真实用户收益，配对市场Bootstrap也不证明多种子稳定性。

后续可独立开展的新研究需要在事先冻结的新协议中补齐单人游戏训练反馈、扩大图训练预算、使用多个隐藏世界及训练种子，并收集真实邀请/共同参与/体验数据。它们本次未执行，不计入验收完成量。完整执行范围、未完成项和恢复状态见《复现验收总报告》。
'''
    path = ROOT / 'reports/FRONTIER_VALIDATION_zh.md'
    path.write_text(text, encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()

# 生成前沿方法报告
