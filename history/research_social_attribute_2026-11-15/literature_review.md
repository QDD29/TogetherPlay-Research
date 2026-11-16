# 好友作为游戏属性的文献定位与轻量模型建议

调研日期：2026-11-15。面向“大数据技术导论”课程项目。现有 `togetherplay_plan_b_2026-11-15` 仅作只读参考；本报告没有修改代码、生成教师标签或运行训练。本文的模型与实验是待验证建议。

## 1. 结论与可讲清的贡献

最适合的主线是：**同一游戏对同一玩家的价值，会随着具体玩伴改变；把“游戏＋玩伴”视作游戏的一个社交版本，联合推荐游戏和玩伴。** 模型用个人游戏价值作锚，学习好友参与时的条件残差。共同空闲时间、谈判与市场调度从主线删除。

这不是新的推荐范式。SIAN 已将好友背书附在具体物品上，并联合建模用户、物品和好友；DICER 已让好友影响随候选物品变化；item splitting、FM 和张量分解早已把上下文纳入物品消费预测。因此，不应写“首次把好友视作物品属性”“首次考虑游戏依赖的社交影响”或“首次联合建模用户、游戏、好友”。直接先例见 [SIAN 作者全文](https://ruobingxie.github.io/publications/ECML-PKDD-20_SIAN.pdf)、[DICER 作者全文](https://njuhugn.github.io/pdf/dicer-www21.pdf)、[Item Splitting 作者机构记录](https://bia.unibz.it/esploro/outputs/journalArticle/Experimental-evaluation-of-context-dependent-collaborative-filtering/991005772936501241)。

课程层面的可信贡献应缩小为三个可核验点：

1. **任务与监督设计**：将推荐对象明确为可共同游玩的 `(g,v)`，评价参与式游戏体验；构造同一 `(u,g)` 下替换好友的成对标签，而不只预测“好友喜欢的游戏我是否也喜欢”。
2. **结构化轻量建模**：在冻结兴趣表征上增加一个低秩的游戏条件社交残差；与加性社交、二阶交互和 TabM 拼接做公平对照，检验结构先验是否有用。
3. **可重复的数据链路**：公开数据与事前特征、一次离线教师生成、版本化缓存、组级划分、GPU seed17，以及可独立重放的成对评估。只能报告模拟世界内的预测和排序表现。

“实际参与改变体验”与“点赞／分享产生背书”是有意义的任务差别，但仅凭这种描述仍不能断言学术首创；SIAN 的动机例子也涉及与配偶共同出游。真正区分应落在数据、目标变量和检验协议上。

## 2. 最邻近文献与技术边界

以下均为作者论文、正式出版页面、作者机构记录或原项目仓库。年份按论文或正式出版日期，不使用搜索引擎抓取日期。正式发表与预印本分别标明。

| 文献 | 已有思想及与本题的关系 | 可借技术与限制 |
|---|---|---|
| **Rendle, 2010, Factorization Machines, ICDM**。[作者论文](https://www.ismll.uni-hildesheim.de/pub/pdfs/Rendle2010FM.pdf) | 用低秩因子表达实值／稀疏特征的交互；用户、游戏、好友、关系特征可直接进入同一向量。 | 必须有 FM 二阶对照。二阶模型已有 `u×g`、`u×v`、`g×v`，所以超过纯加法不等于需要三元模型。它本身不定义共同游玩监督。 |
| **Jiang et al., 2012, Social Contextual Recommendation, CIKM**, pp. 45–54。[作者论文](https://pengcui.thumedialab.com/papers/SocialContextualRec.pdf)、[正式记录](https://doi.org/10.1145/2396761.2396771) | 区分个人偏好与人际影响，并在潜空间融合；“兴趣基础＋社交影响”的叙事已有先例。 | 可借分解思想，不能把简单分支相加作为理论创新。原目标是社交网络中的物品采纳，不是实际搭档参与的体验差。 |
| **Yan & Zhou, 2012, User Recommendation with Tensor Factorization in Social Networks, ICASSP**。[作者机构全文](https://ivg.au.tsinghua.edu.cn/paper/2012_User%20Recommendation%20with%20Tensor%20Factorization%20in%20Social%20Networks.pdf) | 构造 user–interest–friend 三阶关系，推荐相似兴趣的新朋友。 | 说明三元关系与低秩张量并不新。其兴趣是标签、输出是新朋友，不能当作已解决游戏与现有玩伴联合排序。 |
| **Hidasi & Tikk, 2012, Fast ALS-based Tensor Factorization for Context-aware Recommendation from Implicit Feedback, ECML PKDD**。[作者预印本](https://arxiv.org/abs/1204.1259) | iTALS 将上下文作为张量维度；原示例含季节与购买序列。 | 可借低秩多路交互及复杂度分析；上下文换成好友不是新分解算法。当前教师连续标签不应硬套隐反馈 ALS 训练协议。 |
| **Baltrunas & Ricci, 2014, Experimental Evaluation of Context-dependent Collaborative Filtering Using Item Splitting, UMUAI 24:7–34**，2013-02-07 先在线发表。[作者机构记录](https://bia.unibz.it/esploro/outputs/journalArticle/Experimental-evaluation-of-context-dependent-collaborative-filtering/991005772936501241) | 在不同上下文下将同一物品分为虚拟物品。 | “游戏的社交版本”属于这一思想的连续共享参数实现，而非首次提出上下文物品。逐个 `(g,v)` 建独立 ID 会数据稀疏且难以泛化。 |
| **Lu et al., 2020, Social Influence Attentive Neural Network for Friend-Enhanced Recommendation, ECML PKDD**。[作者论文](https://ruobingxie.github.io/publications/ECML-PKDD-20_SIAN.pdf)、[原仓库](https://github.com/rootlu/SIAN) | **最直接先例**。给每个用户–物品对附 Friend Referral Circle；先耦合好友与物品，再按用户聚合影响。 | 必须引用并讨论。可借好友–物品耦合模块。其 FRC 来自已点赞／分享的好友，不是任意候选共玩者；监督是用户物品交互，未据此证明参与体验。 |
| **Fu et al., 2021, Dual Side Deep Context-aware Modulation for Social Recommendation, WWW**。[作者论文](https://njuhugn.github.io/pdf/dicer-www21.pdf)、[作者预印本](https://arxiv.org/abs/2103.08976) | **技术上最直接先例**。候选物品调制历史兴趣，好友权重随候选物品变化，并同时建模物品吸引力。 | 第 3.4 节采用逐维乘积、max pooling 和好友 attention；不要误称其原模块为 FiLM。可借条件化原则，不必引入完整多图 GNN。 |
| **Perez et al., 2018, FiLM: Visual Reasoning with a General Conditioning Layer, AAAI**，预印本 2017。[作者论文](https://arxiv.org/abs/1709.07871) | 用条件信息生成逐特征仿射变换。 | 可用关系向量调制游戏表示；这是通用已有层，应用于好友条件不构成新 FiLM。原验证在视觉推理，不能引用其结果证明推荐有效。 |
| **Wang et al., 2021, DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems, WWW**, pp. 1785–1797，预印本 2020。[正式记录](https://doi.org/10.1145/3442381.3450078)、[作者论文](https://arxiv.org/abs/2008.13535) | 显式特征交叉与低秩结构，证明“低秩交互”有成熟技术先例。 | 可做预算允许时的强交互基线。本题的专门分块、无好友锚与配对损失属于任务约束；不是发明低秩交叉网络。 |
| **Zaheer et al., 2017, Deep Sets, NeurIPS**。[作者论文](https://arxiv.org/abs/1703.06114) | 对集合建模并保持排列不变。 | 多好友扩展可借 `ρ(Σφ(v))`；单个好友主线暂不需要。可变人数必须显式建模，平均池化可能抹掉人数差异。 |
| **Chang et al., 2020, Bundle Recommendation with Graph Convolutional Networks, SIGIR**。[作者论文](https://arxiv.org/abs/2005.03475)、[作者机构全文](https://fi.ee.tsinghua.edu.cn/~gaochen/papers/SIGIR2020-BGCN.pdf) | 将 bundle 与组成物品的关联用于推荐。 | “组合的价值不等于单件相加”可作邻近背景。好友是参与者而非普通商品，不能把商品 bundle 的行为假设直接套用。 |
| **Ma et al., 2022, CrossCBR: Cross-view Contrastive Learning for Bundle Recommendation, KDD**。[作者论文](https://arxiv.org/abs/2206.00242) | 对齐 bundle 视图与 item 视图的表示。 | 提供基础游戏／社交版本多视图思路；当前规模下增加对比损失不是必要主线，也没有证据证明适合本任务。 |
| **Li, Xia & Huang, 2024, RecDiff: Diffusion Model for Social Recommendation**，作者预印本。[原文](https://arxiv.org/abs/2406.01629) | 针对无关或错误社交边污染用户表示，以隐空间扩散进行去噪。 | 近年趋势强调好友关系并非永远有用；应允许社交残差为负。扩散迭代不适合为课程项目增加的首个模块。 |
| **Chen et al., 2024, Dual-domain Collaborative Denoising for Social Recommendation**，作者预印本。[原文](https://arxiv.org/abs/2405.04942) | 同时处理社交域与交互域噪声。 | 可借对两个数据来源分别审计的思路，不应把所有好友连边当正标签；其去噪机制不是“游戏参与增益”监督。 |
| **Wang et al., 2025, Causal Disentanglement for Regulating Social Influence Bias in Social Recommendation, Neurocomputing 618:129133**，2024-03-06 预印本。[作者预印本](https://arxiv.org/abs/2403.03578)、[正式出版页](https://www.sciencedirect.com/science/article/pii/S0925231224019040) | 区分兴趣和社交影响，动态调节后者，讨论盲目消除社交影响可能损失有用信号。 | 可借“分开表示、允许影响强弱变化”。不能因引用因果论文，就把 LLM 配对评分差解释成真实因果效应。 |
| **Gorishniy, Kotelnikov & Babenko, 2025, TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling, ICLR**，预印本 2024。[正式论文 PDF](https://openreview.net/pdf/bebc365e6ad7a313ae48f559c61d88dcf595c492.pdf)、[原仓库](https://github.com/yandex-research/tabm) | 参数共享的 MLP ensemble，是可靠且轻量的表格基线；本身不内置游戏–好友语义。 | 保留为强对照，不能把 ensemble 分支解释成人格／玩家。现工程自称 TabM-style，尚不是官方论文配置复现。 |
| **Li et al., 2026, HOFA: Higher-Order Feature Alignment for Social Recommendation via Contrastive Learning, Data Science and Engineering**，2026-09-15 正式发表。[正式全文](https://link.springer.com/article/10.1007/s41019-026-00367-5) | 以三角 motif、高阶特征对齐、均匀性与去相关改善社交表示。 | 确认 2026 仍有高阶社交结构研究；与本题“具体好友参与的游戏条件价值”不等价。当前数据小，添加此类结构缺少必要性。 |
| **Xi et al., 2023, Towards Open-World Recommendation with Knowledge Augmentation from Large Language Models**，作者预印本，KAR。[原文](https://arxiv.org/abs/2306.10933) | 离线生成并预存用户偏好推理知识及物品事实知识，再适配到推荐模型。 | 支持一次生成、缓存、在线无 LLM 的工程路线；不等于证明生成的玩家反应是真实行为。 |
| **Wang, Cui, Suzuki & Fukumoto, 2024, RDRec: Rationale Distillation for LLM-based Recommendation, ACL Short Papers**, pp. 65–74。[正式全文页面](https://aclanthology.org/2024.acl-short.6/) | 从真实评论相关的用户／物品理由中蒸馏紧凑推荐模型。 | 可借让教师提供语义监督，而非复述数值；其有评论作为证据，本项目若只有合成人格，不能声称获得同等真实偏好依据。 |

额外进展：**Li et al., 2024, DCNv3: Towards Next Generation Deep Cross Network for CTR Prediction**，作者预印本及[原始论文](https://arxiv.org/abs/2407.13349)，探索显式高阶交互、噪声过滤与多分支监督。它再次说明“高阶交互比拼接强”需要实测，不是天然成立；本项目无需同时复现 DCN-V2 和 DCNv3。

## 3. 推荐采用的一个模块

### 3.1 定义游戏的社交版本

令冻结的兴趣表征为 `p_u, e_g, p_v`，事前关系／风格特征编码为 `r_uv`。关系特征可以包含协作方式、沟通偏好、角色互补、熟悉程度，但不能包含本次教师评分、最终接受、体验结果或评分解释的事后字段。用户／游戏画像若含 LLM 语义属性，须独立于目标配对标签提前生成、缓存并在所有基线中公平使用。

建议只增加：

\[
z_{ugv}=\mathbf 1[v\ne\varnothing]\,W_o[(W_g e_g)\odot(W_r r_{uv})],\qquad
e_g^{(u,v)}=e_g+z_{ugv},\qquad
\hat y(u,g,v)=f_\theta(p_u,e_g^{(u,v)}).
\]

`fθ` 是所有社交版本共享的小评分头；关系编码也共享，不为每个好友创建一套网络。低秩宽度可先固定为 8，作为预先约定实现点；不凭空宣称该值最优。若游戏表示与关系表示维数均为 32，三个无偏置投影的参数量是 `32×8+32×8+8×32=768`，未计关系编码与评分头。正式报告应按实际模型重新计数。

此式可等价写为：

\[
\hat y(u,g,v)=b(u,g)+\Delta(u,g,v),\quad
b=f_\theta(p_u,e_g),\quad
\Delta=f_\theta(p_u,e_g+z_{ugv})-f_\theta(p_u,e_g).
\]

无好友时必须通过最终 mask 保证 `z=0`、`Δ=0`。若投影带偏置，仅把好友输入置零不保证残差为零。允许 `Δ<0`，避免把不合拍搭档强行解释成增益。不要把“无推荐”动作 `none=0` 与“独自玩这个游戏”的体验值混为一谈。

这个模块属于低秩双线性交互与条件表示的应用。若评分头是线性／点积，它还可展开为多路低秩交互；若评分头非线性，则是共享头上的条件残差。它没有超出 FM／张量／FiLM／DCN 思想形成新的基础算法。优势是让课程叙述、无好友锚点和实验干预对象一致。

### 3.2 必须解决基准单位与可识别性

现有 LightGCN 的原始点积表示隐反馈兴趣，不与 LLM 的体验等级同单位。因此不能直接令 `y=raw_dot+LLM_delta`。

应先用训练集独玩标签训练小校准头 `b(u,g)`，然后以同尺度联合标签拟合条件模块；可冻结校准头，或继续训练时保留独玩锚损失。成对差分应在同一个评分定义下计算。单靠联合标签不能唯一说明“基础兴趣”与“社交部分”分别学到了什么。

对于不支持独玩的游戏，不能生成不合法的独玩体验并当真实锚。可将主实验限定为支持独玩和共玩的游戏；或明确采用“固定参照搭档”的差分，单列其指标，并不称独玩提升。模式、人数及拥有／访问条件应是合法性规则，时间可用性不进入本轮任务。

### 3.3 与其他候选的取舍

| 候选 | 本项目处理 |
|---|---|
| 低秩条件游戏残差 | 首选主模型。只加一个交互模块，故事和消融都清楚。 |
| `base(u,g)+δ(u,g,v)` 的纯标量三元残差 | 同样合理的更简实现，适合做等价替代；不必和条件游戏向量同时宣称两个创新。 |
| FiLM | 可以替代低秩模块做一个消融，但不与其叠加作为主模型；新增 scale/shift 并不自动更有用。 |
| TabM 拼接 | 强基线；若性能更好，则如实选择它，贡献保留在任务与监督。 |
| TabM 加条件残差头 | 只在主模型确有收益且参数预算允许时尝试；不是本轮必须组件。 |
| 全量 SIAN／DICER／社交 GNN | 方法定位必须讨论；现有小样本上未必值得完整复现。可做标明来源的简化耦合基线，不能称完整复现。 |
| `(game,friend)` 独立 item ID | 稀疏且难处理留出好友／组合，只能作低成本记忆性对照，不作主线。 |
| 多好友集合属性 | 后续扩展。用集合编码保持顺序不变；先证明单好友条件效应，再处理人数、互补与集合交互。 |
| MILP／互惠匹配／协商代理 | 不进入主评价。排序 `(g,v)` 已足以实现游戏–玩伴联合推荐。 |

## 4. 最小但足够严格的基线

所有正式神经模型使用 CUDA、seed17；训练／验证划分、候选集、事前可见信息和教师缓存一致。参数数、训练时间、推理时间分开报告。无需用 CPU HGB 违反现有约束。

| 对照 | 回答的问题 |
|---|---|
| **个人基础 `b(u,g)`** | 完全不使用好友，社交版本是否提供新增预测信息？ |
| **加性 `b(u,g)+a(u,v)`** | 只知道“我喜欢与谁玩”是否足够？固定用户时好友顺序不会随游戏改变。 |
| **二阶 FM／显式两两交互** | `u×g + u×v + g×v` 是否已解释结果？`g×v` 本身能导致跨游戏好友排序反转，所以“反转”不能单独证明三元必要。 |
| **同信息 MLP 拼接** | 显式结构是否胜过普通隐式交互？ |
| **同信息 TabM-style 拼接** | 是否胜过当前已实现且较强的表格学生？不要让主模型独享新语义特征。 |
| **去掉游戏条件的残差模块** | 保持相近参数量，让 `z` 只由 `r_uv` 生成，检验游戏条件是否真正有用。 |
| **主模型去掉配对差分损失** | 收益来自结构还是监督方式？ |

资源允许时补小型 DCN-V2 交叉层，或 SIAN-inspired 耦合头 `c(g,v)=MLP([e_g,p_v]); score=MLP([p_u,e_g,c])`。后者应命名“受 SIAN 启发的简化耦合对照”，不冒充原文全图模型。单好友时对唯一好友做 softmax attention 恒为 1，不应把这种 attention 当作有效设计。

“主模型 vs 只用个人兴趣”远远不足以证明结构创新；至少保留加性、FM2、TabM 拼接与去条件消融。

## 5. LLM 如何真正增加监督

现工程 README 明示：1,800 个最终角色响应全部接受，主要差异由环境约束和人工结算产生；旧标签是链路测试，不能充作丰富语义行为证据。删掉共同空闲时间后，必须重新定义新版本标签；不应继续用依赖旧时间结算的 `y` 来验证新问题。

教师要回答的是**游戏机制与玩家互动方式的匹配**，例如合作游戏中的指导／探索方式冲突、固定角色互补、强竞争模式与轻松社交目的的冲突。它不应收到 `0.5×兴趣+0.3×亲密+0.2×互补` 这类目标公式，也不应收到学生预测、LightGCN 原始打分或预定“此好友应最好”的答案。

建议教师输入：来源明确的游戏描述与共玩机制；两人的训练期历史摘要；事先冻结的风格／关系画像；统一的体验量表。输出只需结构化的体验等级、偏好次序、一个可核查的机制理由和“不确定／信息不足”标识。理由用于质量审计，不直接当作同一条标签的事前预测特征。

需要区分三类信息：

1. **原始证据**：游戏描述、公开拥有与游玩历史、已有好友边；可追溯到数据快照。
2. **语义推断**：从证据总结“偏合作／偏探索”等；标为教师推断，不伪装成玩家自述。
3. **合成设定**：数据中不存在的信任、沟通风格或关系经历；明确标为模拟画像，不能让结果被理解为真实用户规律。

一次离线生成、冻结缓存可借 KAR 的预生成路线；语义理由蒸馏已有 RDRec 先例。本题新增的是专用于游戏–玩伴的监督协议，而不是发明“LLM＋小模型”。[KAR](https://arxiv.org/abs/2306.10933)；[RDRec](https://aclanthology.org/2024.acl-short.6/)。

建议每个训练／评价组固定一个用户与游戏，包含独玩及多个候选好友，或同时包含少量游戏以检验排序反转。可以在一次生成请求内输出完整组的配对判断；记录顺序和提示版本。所有组生成一次后缓存，模型比较阶段零新增 LLM 调用。故障重试／JSON 修复按真实请求数计费，不把“一次生成批次”宣传为“一次 HTTP”。

### 教师标签的最低质量检查

- 检查独玩锚、好友替换与游戏替换是否出现有依据的变化；若所有样本同分，停止训练并报告监督失效。
- 检查相同输入、空好友、匿名 ID 替换、文本顺序变更等预先设计的审计组；一次生成时一并缓存，不能看测试结果再反复挑教师答案。
- 统计正、负、近零差分，以及并列率；不能为了让模型赢而强制固定比例或人为制造反转。
- 用简单数值规则预测教师分数；若规则已几乎解释全部差异，则 LLM 没有展示新增语义价值。
- 人工盲审一小组机制理由是否有文本依据。若未做人工验证，只报告合成监督质量与蒸馏保真度。

## 6. 配对损失与评价能支持什么结论

对同一 `(u,g)` 的两个合法版本定义：

\[
d^{T}_{ug;v_1,v_2}=y^{T}(u,g,v_1)-y^{T}(u,g,v_2),\qquad
\hat d=\hat y(u,g,v_1)-\hat y(u,g,v_2).
\]

可使用 `MSE(yhat,yT)+λ MSE(dhat,dT)`，另保留独玩锚损失。差分项没有创造新的独立样本，只强化同组相对关系；所有配对必须同组划分，不能将一边放训练、另一边放测试。`λ` 只用验证集选择。并列阈值应在评分尺度上预设。

这些配对值是**固定教师和模拟画像内的条件差异**。它们不是实际随机实验，不识别真实社交因果效应，也不是用户 ATE、CATE 或可直接部署的 uplift。相同 LLM 同时生成两种情境，最多控制了模拟输入；没有解决真实偏好误差、未观察关系或环境外推。

主报告应至少有：

- **好友替换排序**：固定 `(u,g)`，比较好友排序准确率、并列感知 pairwise accuracy、差分 MAE。
- **游戏替换排序**：固定 `(u,v)`，比较游戏 Top-K／排序指标。
- **联合推荐**：统一候选 `(g,v)` 上的 Top-1、NDCG 或按冻结教师分数计算的选择后悔值；不得把学生分数充当收益真值。
- **条件反转子集**：同一用户在两个游戏上，对同两位好友的教师排序相反时，模型能否恢复；与 FM2 对照，避免把 `g×v` 的能力误称三元效应。
- **泛化**：完整组留出、留出 `(u,v)` 关系组合和留出 `(g,v)` 组合；若评估未见过的游戏，需要内容表示，不能只用游戏 ID。对“留出好友”明确究竟是未见好友 ID、未见关系边还是未见组合。
- **效率**：总参数与增量参数、GPU 峰值显存、同步推理吞吐及包含特征准备的延迟分别报告；只用 seed17 时，不报告跨种子稳健性。

有限样本下，可按用户或完整情境组 bootstrap 表示固定模拟世界的组间差异；不能把同组生成的多个候选当独立用户扩大显著性。

## 7. 对当前工程的最推荐替换

保留训练期 LightGCN 向量、已有内容寻址缓存思路、组级划分、GPU seed17、无后验特征检查与独立结果审计。

将“六种动作的净效用代理＋市场优化”替换为“合法游戏–玩伴候选的体验排序”。原学生中的 BatchEnsemble／MLP 作为对照继续复用；另建独立新实验目录实现低秩条件游戏残差，不覆盖旧标签和旧结果。

新的主链应为：**训练期兴趣和游戏内容 → 冻结关系／风格画像 → 一次离线配对语义标签 → 共享轻量条件评分器 → 游戏–玩伴联合排序与差分审计。** 这一链条足以体现多源数据整合、表示学习、数据缓存、GPU 小模型训练、可重复评估与应用闭环；无需再添加谈判、共同空闲时间或调度优化来制造复杂性。

最稳妥的成果表述是：“面向共同游玩场景，我们将现有物品条件社交推荐思想转化为带独玩锚的游戏社交版本建模，并检验低秩条件残差在冻结语义监督下，是否比加性社交和通用特征拼接更准确、更高效。”是否优于基线、是否改善真实玩家体验，必须分别等待实验和真实验证。
