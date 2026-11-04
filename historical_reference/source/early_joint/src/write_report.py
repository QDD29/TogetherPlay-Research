from pathlib import Path
import pandas as pd,numpy as np,json,platform,sys,os
R=Path(__file__).resolve().parents[1];r=R/'results'
d=pd.read_csv(r/'all_results.csv');g=d.groupby(['world','policy']).mean(numeric_only=True);ver=json.loads((r/'independent_verification.json').read_text());audit=json.loads((r/'data_audit.json').read_text())
worlds=['heterogeneous','coordination_high','no_social','organic_high','no_overlap','asymmetric'];names={'heterogeneous':'伙伴×游戏影响体验','coordination_high':'协调障碍大','no_social':'无共同体验/关联协调加成','organic_high':'本来容易约局','no_overlap':'时间不重合','asymmetric':'双方收益可能相反'}
policies=['independent','group_average','least_misery','fixed_friend','social_utility','response_aware','direct_outcome','proposed_no_guard','proposed_safe','oracle_safe','oracle_unconstrained']
pnames={'independent':'独立个人推荐','group_average':'个人分数平均','least_misery':'照顾较低个人分数','fixed_friend':'固定伙伴加分','social_utility':'个人＋社交价值适配','response_aware':'共同活动总效用','direct_outcome':'动作结果直接回归','proposed_no_guard':'增量决策无护栏','proposed_safe':'增量决策＋双方护栏','oracle_safe':'真实值约束Oracle','oracle_unconstrained':'真实值无约束Oracle'}
def md(cols,rows):return '| '+' | '.join(cols)+' |\n|'+'|'.join(['---']*len(cols))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n'
primary=[]
for w in worlds:
 a=g.loc[(w,'independent')];b=g.loc[(w,'proposed_safe')];c=g.loc[(w,'direct_outcome')]
 primary.append([names[w],f'{a.mean_net_gain_per_pair:.6f}',f'{b.mean_net_gain_per_pair:.6f}',f'{b.mean_net_gain_per_pair-a.mean_net_gain_per_pair:+.6f}',f'{c.mean_net_gain_per_pair:.6f}',f'{b.linked_pair_pct:.2f}%'])
comparison=[]
for p in policies:
 x=g.loc[('heterogeneous',p)];comparison.append([pnames[p],f'{x.mean_net_gain_per_pair:.6f}',f'{x.extra_joint_per_100_pairs:.3f}',f'{x.harmful_joint_per_100_pairs:.3f}',f'{x.budget_utilization:.4f}'])
smooth=[]
for w in worlds:
 a=g.loc[('smooth_'+w,'independent')];b=g.loc[('smooth_'+w,'proposed_safe')];smooth.append([names[w],f'{a.mean_net_gain_per_pair:.6f}',f'{b.mean_net_gain_per_pair:.6f}',f'{b.mean_net_gain_per_pair-a.mean_net_gain_per_pair:+.6f}',f'{b.linked_pair_pct:.2f}%'])
mech=pd.read_csv(r/'mechanism_ablations.csv').groupby(['world','ablation']).mean(numeric_only=True)
mechrows=[]
for p,n in [('no_experience_gain','不建模共同体验加成'),('item_invariant_friend_gain','加成只看伙伴、不随游戏变化'),('no_partner_head','体验预测不看伙伴'),('shuffled_partner_head','训练时打乱伙伴特征'),('force_symmetric_utility','强制双方体验相同'),('full_ordered','完整方向性模型'),('single_side_only','只许单侧邀请，保留个人推荐'),('dual_unlinked_only','只许双侧独立展示，保留个人推荐'),('dual_linked_only','只许双侧关联，保留个人推荐')]:
 x=mech.loc[('heterogeneous',p)];mechrows.append([n,f'{x.mean_net_gain:.6f}',f'{x.harmful_joint_per100:.3f}'])
text=r'''# Steam 共同体验增量与双向曝光协调：调研、实现与受控实验

日期：2026-10-31。**本轮真实完成：数据读取和个人推荐回放、36套模拟日志上的模型训练、6个跨机制迁移评价、机制对照及资源和复算检查。共同体验、邀请和共同参与全部为模拟，不是真实玩家实验。**

## 结论摘要

本项目可以做成“何时值得系统出面约局”的可运行机制研究。经验上，在人为设置的伙伴×游戏体验差异、协调障碍存在且训练测试同机制时，显式比较无干预/个人/单侧/双侧关联的净收益，优于只按个人或社交总分排序；在无时间重合时回退个人推荐，已有约局概率很高时改善很小或略负。跨机制直接迁移则明显失败。

不能把此结果解释为真实Steam玩家满意度提高。模拟器和结构化预测器共享部分分解，且若干上下文/响应率直接作为可观测输入，存在有利于结构化方法的设计偏差。没有真实好友、同局、邀请、体验标签，无法由当前数据识别真实共同参与效应。

另一个必须纠正的文献结论：VLDB 2020 SVGIC已定义τ(u,v,c)，且明确允许τ(u,v,c)≠τ(v,u,c) [R01]。不能将“游戏相关、双方不对称的社交价值”声称为首次提出。课程级候选贡献应收窄为：方向性共同体验与推荐动作增量分开估计，给出有个人退路和曝光成本的选择规则，并系统验证边界。是否超出全部现有工作尚未证明。

## 1. 文献范围与采用边界

`literature/literature_matrix.csv`收录19条原始研究线索，其中14条在2024—2026年首次发布/更新。读取深度区分全文相关章节、作者摘要和出版社检索摘要；不是全部逐字精读。核心先例：

- [R01] SVGIC，PVLDB2020：物品相关、方向性社交效用与共同展示。定义在第5页，不是固定好友加分。
- [R08] E3IR，RecSys2024：多值干预增量和预算分配。借鉴动作增量＋多选择背包，不复现其可微ILP或单调性约束。
- [R09] UpliftRec，SIGIR2024：曝光比例作为处理、效果估计与动态规划。
- [R10] NIRec，2024/2025：调整邻居曝光并考虑对邻居的损伤，使用真实数据上的半模拟验证；与本方案非常接近，必须承认。
- [R11] CFRR，KDD2025的TSMO研讨会：互惠接受与曝光偏差；不是KDD主会论文。
- [R12] Matching-market OPE，RecSys2025：利用中间响应标签改进DiPS/DPR。当前仅实现标准IPS/DM/DR，不能冒称复现DPR。
- [R13] MODE，RecSys2026：互惠推荐直接效应和双方最优，说明“动作影响双边体验”本身已有先例。
- [R03,R04,R05,R06] C3、ConfGR、MGEGR、IConcen提供对比学习/Transformer/超图群体表征，但现有Steam数据没有相应真实群组行为监督，本轮没有为了技术名称硬加模块。
- [R15] RecSys2026并列分数研究提醒检查评分压缩和确定性打破并列。本轮因此显式诊断并保留平滑映射敏感性。
- [R07] AgentGR2026预印本研究LLM群体模拟。本轮不使用收费LLM代理，更不让同一个LLM同时制造用户和判定方法成功。

完整来源、版本、采用/未采用原因见 `literature/LITERATURE_zh.md`。当前任何名为social_utility的对照都只是SVGIC目标思想的适配，不是其算法性能复现。

## 2. 真实数据与模拟数据的边界

已从用户附件读取并按AppID对齐拥有、老游戏训练图、合作类标签和LightGCN向量。用户来源保持不变，不拼接评论数据匿名用户。原始输入不覆盖。

''' + md(['项目','本轮读取/回放'],[
['用户',audit['users']],['老游戏',audit['warm_items']],['个人图训练关系',audit['graph_train_edges']],['全拥有关系',audit['ownership_edges_full']],['有合作类标签的老游戏',audit['cooperative_tagged_warm_items']],['对应拥有关系',audit['cooperative_owned_edges']],['至少12款候选且至少5条训练历史的用户',audit['eligible_users']],['真实个人留出评价用户',audit['personal_replay']['n_users']],['个人LightGCN回放NDCG@20',f"{audit['personal_replay']['ndcg20']:.8f}"]]) + r'''
个人LightGCN是已有seed17权重，本轮重新评分核验，未重新训练。合作标签仅是候选过滤代理，不能保证当前平台/版本/模式兼容。

真实存在：个人游玩、拥有关系、游戏内容、历史训练表示。
人为设定：伙伴配对、在线重合、自然约局概率、协调障碍、主动邀请倾向、接受概率、共同体验、曝光动作及反馈。共同拥有一款游戏不等于共同玩过；两个玩家不是真实已验证的好友。

## 3. 实际技术路线

**LightGCN缓存 → 双方共同拥有的合作候选 → 方向性体验与共同参与概率模型 → 有个人退路的增量动作估值 → 曝光预算下精确选择。**

此分支不使用原来的冷启动残差扩散。为模拟器和轻量预测器，将真实64维用户向量、128维游戏内容各投影为6维上下文。个人分数经人为映射成为0.28—0.68的模拟单人体验：这不是经验校准的满意度概率。

体验预测器用共享的XGBoost回归器，输入有序(u,v,g)和逐元素二阶/三阶交互；交换u、v重新预测另一人的体验。共同参与分类器输入同样的前置特征、可用性与动作。另有动作结果直接回归强对照。树模型不是新架构；新近文献主要用于问题建模、预算决策和离线评价。

只在实际发生模拟共同活动的日志中提供体验反馈，不把所有动作的真值交给训练器。每条随机日志选择36个离散动作之一，记录概率1/36。体验回归150棵树，参与分类100/200树仅按验证logloss选定，直接结果回归200树。深度4、学习率0.06，两线程。

## 4. 把两种“增益”严格分开

体验变化：H_u(u,v,g)−S_u(g)，另一方向单独计算。

动作增量：V(a)=E[W_u(a)+W_v(a)]−E[W_u(无干预)+W_v(无干预)]−价格(a)。选择动作时个人推荐也在同一候选集合中，所以可与同预算的独立个人推荐比较。

具体模拟假设：自然共同活动以q发生且已承诺，不被新推荐替代。非自然分支可能发生推荐促成的共同活动，也可能只由直接接触卡片的人独玩。令p_a为扣除自然活动后的新增共同参与概率，b为无活动的外部选择体验，r为直接卡片独玩响应率，则

```
D_u(a) = p_a * (H_u - b_u)
       + (1 - q - p_a) * r_u(a) * (S_u(a) - b_u)
V(a)   = D_u(a) + D_v(a) - 0.008 * exposure_count(a)
       - 0.012 * I(action is linked dual exposure)
```

r、q及可用性在当前原型中被当成已知校准输入，不是从真实日志学出来的。模拟和结构化预测共享此分解，不能用匹配的模拟成功证明此公式真实。

共同体验护栏要求预测的两人体验均≥0.55、两人的无干预相对期望收益均≥−0.01。它只是点估计过滤器，不保证真实无人受损，也不是相对每个人最佳个人推荐的逐人非劣保证。

## 5. 动作和资源约束

每个会话16对互不重叠的用户，每对8款双方拥有的合作标签游戏；共36个离散动作：不推荐、只向一人个人推荐、各自个人推荐，以及每款游戏上的单侧u、单侧v、双侧独立、双侧关联。一个曝光位价格0.008，关联附加价格0.012；这些都是模拟效用单位。

所有方法共享最多24个曝光位，允许不用满，不强制为共同活动浪费位置。使用精确多选择背包动态规划。它在这一限制问题上精确，但不是任意好友网络最优解；用户对预先配好，没有执行全局“找哪位朋友”优化。对重叠邀请、抢人、时间竞争和长期疲劳未建模。

## 6. 实验规模与时间隔离

主实验：6个世界×3个种子，每次6400训练对、1600验证对、1600测试对。每训练对4条随机动作日志，共25600条；每测试对4条日志用于离线评价诊断。18次主训练共460800条模拟日志，不是460800条真实Steam邀请。

按用户隔离模拟训练、验证、测试；同一会话不重复用户。三个种子是模拟与树模型种子，共用同一个真实LightGCN权重；不代表三次完整图训练。原个人图仍包含这些用户的既有行为，因此不是用户冷启动。不同环境可能复用相同个体/情境，不把全部种子展开当独立真实人群。

主程序与协议哈希在批量运行前冻结；检查点在测试前写盘。全量运行后做了伙伴打乱、方向对称和动作限制探索性消融。发现分数并列后，固定新的平滑映射并把全部6×3重新跑一遍，未用新结果选定更好映射。还有在协调障碍大环境训练后、不重训迁移到两个新机制的6次评价。

## 7. 主实验结果：全部为模拟净收益

下表为三个模拟种子均值。净收益是每对相对于无干预的双方总收益减成本；不是点击率、满意度百分点或真实社会收益。独立个人推荐也使用同一24曝光预算。

''' + md(['世界','个人推荐','增量＋护栏','差值','直接结果回归','关联双推比例'],primary) + r'''
![模拟收益与迁移失败](figures/simulation_policy_gains.png)

在无共同体验加成环境中，关联双推降为零，但单侧邀请仍可能以一个曝光影响两人，故新共同活动并非一定为零。时间完全不重合时依赖已知可用性将共同概率置零，准确回退个人推荐，这不是模型从未知信息中发现了无法同玩。

本来容易自行约局时，三个种子相对个人推荐差值约为+0.000206、+0.000206、−0.000098，不宜称稳定增益。

### 7.1 异构环境完整策略比较

''' + md(['策略','模拟净收益／对','新增共同活动／100对','一方体验<0.55的新增活动／100对','曝光预算使用率'],comparison) + r'''
“有害”在这里是模拟阈值定义，不是现实伤害率。社交效用适配方法能产生更多共同活动，却未必有更高的扣成本期望收益。Oracle使用全部反事实真值，只用于评价上界，不能部署；它不能当作训练模型输入。

## 8. 机制消融与同预算动作比较

这些额外对照使用相同参与概率模型与相同预算求解器，尽量分离体验头和策略的作用。伙伴打乱只打乱训练中的伙伴特征及其交互项，保留目标用户/游戏/反馈，测试不打乱；会改变输入分布，不能视为完美因果实验。

''' + md(['异构环境对照','模拟净收益／对','低于体验阈值的活动／100对'],mechrows) + r'''
方向性在反向收益世界更明显：完整模型的不良共同活动约0.656／100对；强制双方体验相同为2.795／100对，但总净收益相近。说明不能只盯双方总和。

协调障碍大的世界中：允许双侧关联的完整模型净收益0.403698；仅单侧邀请或仅双侧独立展示（均允许个人退路）都回到0.351251。这个差异是在相同曝光上限下测得，但仍由模拟器中特意设计的协调增益机制支撑，不证明真实Steam中存在如此强的效果。

## 9. 两类必须保留的不利证据

### 9.1 场景迁移失败

从协调障碍大世界学到的模型，直接用到“无共同体验加成”世界时，净收益0.288280，个人推荐0.319236；仍对55.33%的用户对选择关联曝光。迁移到另一套非线性体验公式时，净收益0.304170<0.319236，低于阈值的活动升至9.013／100对。

因此，本方法不能声称自动适应未知新世界；需要真实日志校准、分布变化检测和保守回退，这些还未实现。

### 9.2 评分压缩和并列风险

主模拟单人分数采用截断归一化，在约92.46%的测试对中，多个双侧候选并列为个人总分最高。个人平均与least-misery在主表相同，不应误解为两种真实方法普遍等价。做了135组随机打破机器级并列的测试，结论方向未翻转，但这种高并列使主对照显得偏弱。

为此固定平滑sigmoid而非截断的分数映射，完整重训另18套。结果如下：

''' + md(['平滑映射世界','个人推荐','增量＋护栏','差值','关联双推比例'],smooth) + r'''
收益幅度明显小于主实验，主要方向仍成立；“本来就容易约局”中变成略负。不能只报告主实验中的较大收益。

## 10. 离线策略评价不是万能补数据工具

记录动作概率已知为1/36，另用测试随机日志比较IPS、直接结果预测DM和标准Doubly Robust。主+迁移批次中，proposed_safe的平均绝对误差约DR0.01770、IPS0.08001、DM0.03332（完整主+平滑表另见CSV）。每次6400日志只有约1/36与策略所选动作匹配，奖励稀疏且有方差。不能据此宣称DR总能给出准确结论。

真实Steam输入没有曝光日志和倾向概率，不能直接对其运行这些估计后宣称因果。重叠网络中需要额外考虑干扰 [R12,R14]。本包模拟只有预设组内干扰，跨组无干扰；适用于教学验证，而非完整社交网络的因果识别。

## 11. 复算、回放与成本

''' + md(['核验/资源','实际记录'],[
['程序检查', '62项通过；包括12个DP与穷举对照、期望公式的Monte Carlo检查、真实拥有集合及隐藏真值隔离'],
['主/平滑训练', '18＋18套；额外6次不重训迁移评价'],
['策略评价',ver['policy_evaluations']],['独立重算决策',ver['decision_rows_independently_recomputed']],['独立汇总指标',ver['scalar_metrics_independently_recomputed']],['最大数值误差',ver['max_numeric_difference']],
['新模型训练CPU时间合计',f"{ver['training_seconds_sum']:.2f}秒"],['所有模型运行核心时间合计（不含迁移）',f"{ver['runtime_sum_not_including_shift']:.2f}秒"],['真实数据读取/个人回放峰值RSS',f"{audit['peak_rss_MiB']:.1f} MiB"],['主/平滑训练进程峰值RSS',f"{ver['max_peak_RSS_MiB']:.1f} MiB"],['新增机制消融峰值RSS','508.4 MiB'],['GPU显存','未测；无CUDA实测']]) + r'''
主实验18套含迁移实际脚本墙钟约104.95秒，平滑18套单进程约65.51秒；与合计CPU任务计时口径不同。这些不包括文献调研/报告。阶段峰值不能相加推断显存。没有运行在用户的9800X3D/5070Ti上，不把本环境结果冒充本机性能。

内存是Linux进程RSS高水位，包含解释器、数据和模型。回放还单独用10ms RSS采样核对。稀疏矩阵处理与批量预测可在目前规模运行，但没有做分布式数亿边基准。DuckDB/PyArrow安装因网络失败，没有使用，不声称做了Spark/流式平台工程。

## 12. 现在能交付什么，仍欠什么

已经有：真实数据个人表示回放、双人候选构造、有限动作模拟器、三个可训练预测器、预算DP、完整策略对照、反例世界、迁移失败、原始日志、模型、逐对动作、独立复算和源码。

尚没有：真实朋友图和同局/接受/满意度标签；从真实行为识别共同体验因果效应；随意重叠好友网络的全局伙伴选择；分布变化时可靠安全保证；当前本地5070Ti显存数据；新模型超过所有近期论文的比较。

推荐主线保持为“何时共同推荐值得占用第二个位置”。当前能作为课程的半模拟机制研究，不宜包装成已经证明实际玩家受益的产品算法。下一阶段的关键不是再叠一层GNN，而是依据 `configs/real_data_schema.json` 采集经同意的邀请/同局/双方体验与随机曝光日志；允许先小规模受控演示，不在未经用户同意时自动发送邀请。

## 13. 可接受的最终贡献表述

> 本项目以真实Steam个人行为与拥有集合为输入，构建带有方向性共同体验和曝光动作的半模拟推荐环境。在同等曝光预算下，比较独立个人推荐、单侧邀请、双侧独立曝光和双侧关联推荐，研究扣除自然共同参与和协调成本后的增量决策。实现双方体验护栏，并通过机制消融、评分尺度变化和跨机制迁移，揭示共同推荐的收益与失败条件。

不能把上述文字改成“首次考虑游戏相关社交效用”或“真实用户收益提升”。主要科学成果是明确区分、可运行实现和可被证伪的机制测试；领域首次性与真实增益仍未确立。
'''
(R/'REPORT_zh.md').write_text(text,encoding='utf-8')
status={'literature_records':19,'recent_records_2024_2026':14,'engineering':'PASS_WITH_SIMULATION_SCOPE','real_personal_replay':'PASS','real_joint_effect':'NOT_IDENTIFIED_NO_LABELS','joint_mechanism':'CONDITIONAL_SUPPORT_IN_SPECIFIED_SIMULATIONS','global_partner_selection':'NOT_IMPLEMENTED_FIXED_DISJOINT_PAIRS','distribution_shift':'FAILURES_OBSERVED','originality':'NARROW_CANDIDATE_NOT_ESTABLISHED_FIRST','main_training_runs':18,'smooth_sensitivity_training_runs':18,'shift_evaluations':6,'mechanism_rows':81,'tie_rows':135,'main_and_sensitivity_policy_rows':462,'real_friend_or_joint_data_available':False,'gpu_vram':'NOT_MEASURED'}
(R/'STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
print('report chars',len(text))
