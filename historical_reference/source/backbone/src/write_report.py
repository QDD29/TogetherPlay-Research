from common import *
import pandas as pd
assert (ROOT/'results/all_computation_complete.json').exists()
df=pd.read_csv(ROOT/'results/all_metrics.csv');summary=json.loads((ROOT/'results/analysis_summary.json').read_text());audit=json.loads((ROOT/'results/input_audit.json').read_text());source=json.loads((ROOT/'results/original_source_audit.json').read_text());verify=json.loads((ROOT/'results/independent_verification.json').read_text());frozen=json.loads((ROOT/'results/frozen_before_test.json').read_text());resources=pd.read_csv(ROOT/'results/training_resources.csv')
names={'mf':'BPR矩阵分解','lightgcn':'LightGCN','xsimgcl':'XSimGCL','dimcl':'LightGCN＋DimCL'};kinds=list(names);modes=['dm_content','dm_retrieval_direct','dm_reference_residual']
def table(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
def fmt(vals,pct=False):
 vals=np.asarray(vals);scale=100 if pct else 1;return f'{vals.mean()*scale:.3f} ± {vals.std(ddof=1)*scale:.3f}' if pct else f'{vals.mean():.6f} ± {vals.std(ddof=1):.6f}'
primary=df[(df.split=='test')&(df.transfer=='dm_reference_residual')];winner=primary.groupby('kind').ndcg20.mean().idxmax();pre=frozen['pretest_residual_backbone_choice'];bestall=df[df.split=='test'].groupby(['kind','transfer']).ndcg20.mean().sort_values(ascending=False)
mt=[];rt=[]
for k in kinds:
 row=[names[k],fmt(df[(df.kind==k)&(df.split=='warm_test')].ndcg20)]
 for m in modes:row.append(fmt(df[(df.kind==k)&(df.split=='test')&(df.transfer==m)].ndcg20))
 mt.append(row);pp=primary[primary.kind==k];rt.append([names[k],fmt(pp.recall20,True),fmt(pp.ndcg20),fmt(pp.item_macro_recall,True),fmt(pp.catalog_coverage,True)])
contentrows=[]
for _,r in df[(df.kind=='content_baseline')&(df.split=='test')].iterrows():contentrows.append([r['transfer'],f"{r.recall20*100:.3f}%",f"{r.ndcg20:.6f}"])
costrows=[]
for k in kinds:
 d=resources[(resources.stage=='teacher_training')&(resources.kind==k)&resources.selected_for_transfer.astype(bool)];g=resources[(resources.stage=='transfer_training')&(resources.kind==k)&(resources.method=='dm_reference_residual')]
 iso=json.loads((ROOT/f'results/isolated_cost_{k}.json').read_text());costrows.append([names[k],f'{d.elapsed_seconds.mean():.2f}',f'{g.elapsed_seconds.mean():.2f}',f'{d.peak_RSS_MiB.max():.1f}',f"{iso['median_train_step_seconds']:.4f}",f"{iso['resources']['peak_RSS_MiB']:.1f}"])
hps=[]
for k in kinds:
 s=json.loads((ROOT/f'results/selections/{k}.json').read_text());hp=json.loads((ROOT/'protocol.json').read_text())['pilot_configs'][k][s['selected_config']];epochs=[json.loads((ROOT/f"results/teachers/{k}_s{seed}_c{s['selected_config']}/finished.json").read_text())['best_epoch'] for seed in [17,29,43]];hps.append([names[k],len(s['pilot_val_scores']),hp['lr'],hp['cl_weight'],str(epochs)])
mix=pd.read_csv(ROOT/'results/mixed_summary.csv');mixrows=[]
for k in kinds:
 q=mix[mix.kind==k];mixrows.append([names[k],fmt(q.ndcg20),fmt(q.cold_recall20,True),fmt(q.cold_slot_share,True)])
for _,q in mix[mix.kind=='content_baseline'].iterrows():mixrows.append(['TF-IDF',f'{q.ndcg20:.6f}',f'{q.cold_recall20*100:.3f}%',f'{q.cold_slot_share*100:.3f}%'])
contrasts=pd.read_csv(ROOT/'results/paired_contrasts.csv');conrows=[]
for other in kinds:
 if other==winner:continue
 l=winner+'__dm_reference_residual';r=other+'__dm_reference_residual';a=contrasts[(contrasts.left==l)&(contrasts.right==r)&(contrasts.metric=='ndcg')];sign=1
 if not len(a):a=contrasts[(contrasts.left==r)&(contrasts.right==l)&(contrasts.metric=='ndcg')];sign=-1
 a=a.iloc[0];lo=a.user_bootstrap_lo95 if sign==1 else -a.user_bootstrap_hi95;hi=a.user_bootstrap_hi95 if sign==1 else -a.user_bootstrap_lo95
 conrows.append([names[winner]+'−'+names[other],f'{sign*a.difference:+.6f}',f'[{lo:+.6f}, {hi:+.6f}]',', '.join(f'{sign*a[c]:+.6f}' for c in ['seed17_difference','seed29_difference','seed43_difference'])])
strength='验证预选与测试均值排序一致。' if pre==winner else '验证预选与测试均值第一名不一致；不得把测试反选描述成预先选定或独立确认。'
text=f'''# Steam 冷启动：四类协同底座的全量多种子比较

## 结论摘要

在**固定参照残差扩散流程**下，本轮测试NDCG@20均值最高的是 **{names[winner]}**。测试之前按冷验证结果选中的底座是 **{names[pre]}**。{strength}

本轮完成 **{summary['teacher_trainings']}次底座训练、{summary['diffusion_trainings']}次扩散训练**，包括验证搜索、12个最终底座实例及其对应的36条生成配置。三个种子分别重新训练老师和生成器，不再共享同一个老师。数据、内容表示、参照选择、候选范围和生成器预算保持统一。

这些是**当前Steam样本、CPU适配和有限训练预算下的结果**，不是论文排行榜复现，也不是各模型最佳能力上限。{summary['selected_teacher_at_budget_boundary']}/12个选中底座在30轮上限取得最佳暖验证结果，说明不能宣称全部充分收敛。旧冷游戏划分此前已被研究查看，本轮为后续探索比较。

## 1. 数据来自哪里，是否仍是真实实验

已直接从最初用户上传的原始ZIP重新加载`train.npz`与`items.npy`，逐列核验当前暖/冷矩阵，全部精确相等。原ZIP SHA256：`{source['source_sha256']}`。

| 数据 | 规模 |
|---|---:|
| 原始用户／游戏目录 | 10,000／33,889 |
| 当前研究游戏 | 5,813 |
| 暖游戏 | 4,069 |
| 暖训练关系 | {audit['graph_train_edges']:,} |
| 暖验证／暖测试关系 | 各{audit['warm_validation_edges']:,} |
| 暖测试用户 | {audit['warm_test_users']:,} |
| 冷验证游戏／评价用户 | 871／8,856 |
| 冷测试游戏／评价用户 | 873／9,063 |
| 冷测试合格用户的真实目标 | 146,505 |

与前一轮区别：在680,108条暖关系内部按用户再留出验证/测试；少于10条暖历史的用户不做内部留出，保证冷评价用户至少保留5条训练历史。图中只有616,824条暖训练边；所有底座和内容基线使用同一份用户历史。原先的冷用户集合不变。新表不能与旧20轮BPR老师成绩直接相减后归因于新架构。

整款冷游戏不进入协同训练或负采样目录。暖游戏内容近邻排除自身；冷游戏参照仅能来自暖目录。未使用拥有图、差评数据、旧PIA权重或旧BPR权重。

## 2. 实际模型与统一流程

- **MF**：可训练用户/物品64维向量，BPR损失。
- **LightGCN**：归一化用户—物品图传播，平均原始与两层表示。
- **XSimGCL**：符号一致的归一化噪声、第一层与最终表示之间的InfoNCE；按公开实现平均传播层，不含原始层。
- **LightGCN＋DimCL**：四个可训练噪声网络，维度因素、推荐梯度因素与Gumbel去噪掩码；保留二阶梯度。不是简单维度随机丢弃，也不是XSimGCL＋DimCL。

老师向量统一使用最大绝对物品坐标重缩放，用户向量反向缩放保持点积不变。对每个选中的老师，从头训练同样的3种100轮生成器：普通内容条件扩散、同参照信息的整向量生成、参照残差扩散。沿用前轮128维内容、64维协同向量、200个扩散步骤、五个验证检查点，不进行测试调参。

这些是官方机制的**轻量CPU适配**。BPR批次65,536、每侧最多512个不同节点用于CL、共同原始向量平方L2、统一两层及30轮预算，与原论文各自配置不同。DimCL稀疏乘法二阶梯度和因子公式都做了独立检查，但不声称与作者GPU训练逐步数值等价。完整边界见[来源与适配](provenance/SOURCES_AND_ADAPTATIONS.md)。

## 3. 参数与选择规则

先在seed17上按暖验证NDCG@20选底座配置和检查点，然后固定配置重训seed29、43。每个生成器只按冷验证NDCG@20选择epoch20/40/60/80/100。所有检查点哈希冻结后，才统一计算本轮测试指标。

第一组DimCL参数30轮BPR仍约0.6907，接近初始化；因此在尚未进行当前测试评分时，追加低CL权重.001的两档学习率对照，并同样应用于XSimGCL。保留所有差的配置，没有把它们删掉。此为**验证驱动的自适应扩展**，不是从头固定的等数量搜索。原协议v1与补充后的v2均归档。

{table(['底座','候选配置数','选中学习率','选中CL权重','17/29/43最佳老师轮数'],hps)}

## 4. 老游戏和新游戏必须分开看

下表均为三次训练的均值±样本标准差。第一列暖测试在4,069候选中评价7,849用户；后三列冷测试在873候选中评价9,063用户。**暖任务与冷任务的数值不能直接相比；同一任务内比较底座，三种冷生成方式也可彼此比较。**

{table(['底座','暖游戏NDCG@20','普通条件扩散：冷NDCG','同信息直接生成：冷NDCG','参照残差：冷NDCG'],mt)}

固定残差主流程的更多冷指标：

{table(['底座','Recall@20（%）','NDCG@20','物品宏召回（%）','目录覆盖（%）'],rt)}

![相同残差流程的冷启动比较](figures/cold_backbone_comparison.png)

Recall@20是找回每个用户真实冷目标的比例，不是推荐列表正确率；NDCG进一步考虑位置。目录覆盖不能单独作为准确率证据。

### 同历史内容基线

{table(['基线','冷Recall@20','冷NDCG@20'],contentrows)}

原始TF-IDF与128维SVD都只使用同一暖训练历史。它们帮助区分“协同空间是否值得生成”与“换老师是否更好”。不把内容基线排除在最终判断之外。

## 5. 不确定性与效应范围

以下比较针对固定残差流程。区间是对同一用户的差值先平均三个种子，再做2,000次配对用户bootstrap；三个种子本身的差值单独列出。

{table(['比较','NDCG均值差','用户配对95%区间','三个种子的差值'],conrows)}

区间条件于已训练模型与当前物品划分，不包含新物品集合抽样不确定性，未进行跨所有探索比较的多重检验修正。不能把用户×种子当独立样本；三个种子不足以证明全局稳定性。预定历史长度分组结果见`results/user_subgroups.csv`，未按测试挑选有利人群。

## 6. 暖冷游戏共同竞争的次要诊断

这是在测试前另行固定的诊断，不参与主选择。使用4,069暖游戏＋873冷游戏，共4,942候选；屏蔽训练历史，真实目标合并暖测试和冷测试正例，仍使用同一9,063用户。另报告只针对冷游戏的召回，以及推荐位置中冷游戏占比。没有为任何模型额外调整暖冷分数校准。

{table(['底座（残差流程）','混合目录NDCG@20','冷游戏Recall@20（%）','列表中冷游戏比例（%）'],mixrows)}

混合目录与冷目录单独评价是不同任务。这里显示出新老物品竞争失衡；生成表示、分数校准等都可能相关，本轮未通过干预确证具体原因。不能用它宣称真实线上满意度，也不能把4,942候选称为33,889款全目录压力测试。

## 7. 成本与内存

环境为CPU，无CUDA可用；每worker2线程，最多2个worker并行，容器上限4GiB。每个进程每10ms采样RSS，并与Linux进程内存高水位取较大值。该数包含解释器、框架、图和数据，不是显存，也不是仅模型参数。

{table(['底座','老师训练均时/秒','残差生成器训练均时/秒','老师峰值/MiB','独占单步中位时/秒','独占成本测试峰值/MiB'],costrows)}

前两列包括相应验证开销，来自并行实验环境，不应与独占CPU论文耗时直接比。后两列是在全部训练完成后，逐模型单worker读取真实图和训练权重，2个预热加5个计时更新的独立测量；BPR批次仍为65,536。内存峰值不能相加推断进程自身显存。不同机器速度会不同。

全部成功底座/生成器训练的进程耗时合计{summary['total_training_process_seconds']:.2f}秒；多个进程并行，所以这不是实际墙钟总耗时。最大训练进程峰值{summary['max_training_peak_RSS_MiB']:.1f}MiB。没有测8GB显卡，不提供显存保证。

## 8. 核验与可复现性

- 最初原始ZIP逐列核验通过，源文件哈希与交接记录一致。
- 固定归一化图的前向、一阶与二阶梯度与稠密表达核对；DimCL因子计算与公开张量形式核对；各模型梯度有限且非零。
- 独立逐用户复算{verify['ranking_rows_independent_metrics']:,}份排名对应指标；最大误差{verify['max_metric_error']:.3g}。
- 从保存的向量重建{verify['ranking_rows_reconstructed_from_saved_embeddings']:,}份完整测试排名；与输出一致。
- {verify['mixed_variants_verified']}组混合目录结果独立复算，推荐不含训练历史。
- 所有检查点与配置冻结哈希保持不变。验证检查点回放与训练时结果一致。

这些核验支持实现和计算可信，不是算法首创、论文复现、收敛性或线上因果效果的证明。异目录打包回放另见`results/portable_replay_independent.json`；记录实际解压路径、各模型seed17的向量与排名比对结果。

## 9. 如何用于项目

以本轮固定残差流程为选择范围，测试均值领先者是{names[winner]}，验证预选为{names[pre]}。{strength}优先依据这套任务的端到端冷启动指标和资源代价，而不是论文年份、模块数量或只看老游戏成绩。

比较不同底座的结果不等于证明残差改动本身有效；普通条件扩散、同信息直接生成和内容基线都必须保留。若某个更强老师下残差收益消失，就如实作为机制边界，不能把换老师带来的提高记作残差创新。

当前结论只适用于活跃条目上的整游戏隐藏行为模拟。元数据是回顾性快照，未观测不是明确负偏好；新游戏真实首发、购买与满意度，需要其他证据。

### 当前工程选择

本轮建议**LightGCN作为主实现底座，LightGCN＋DimCL保留为准确率优先的进阶对照**。这不是说DimCL已经被证实劣于LightGCN：DimCL的冷召回均值更高，但NDCG差异区间跨零，训练更贵，目录覆盖和物品宏召回更低。若只按当前冷测试的用户平均准确率点估计，DimCL排名第一；不能把这一点估计说成已确定的全局最优。

验证与测试的排序不一致、原始TF-IDF仍更强、混合目录冷召回明显退化，都是当前必须保留的边界。因此主产品场景应先限定为新游戏专属候选推荐，不能直接声称已解决新老游戏统一排序。

## 10. 文件入口

- [运行说明](README_zh.md)
- [主流程结果](results/primary_cold_results.csv)
- [全部单次成绩](results/all_metrics.csv)
- [汇总表](results/summary.csv)
- [配对差值](results/paired_contrasts.csv)
- [资源账本](results/training_resources.csv)
- [独立核验](results/independent_verification.json)
- [来源与适配](provenance/SOURCES_AND_ADAPTATIONS.md)
'''
(ROOT/'REPORT_zh.md').write_text(text,encoding='utf-8');print('Report written',winner,pre)
