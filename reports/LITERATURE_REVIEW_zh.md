# TogetherPlay 前沿研究综述与路线选择

核验日期：2026-11-04。对应机器可读清单：[`literature_matrix.csv`](../literature/literature_matrix.csv)。

## 1. 文档身份与结论

**这是依据本次可用原始来源新整理的 15 项文献综述，不是找回先前链接中的 25 项矩阵。** 早期工程附带的文献文件、历史报告，以及本次新整理的清单属于不同材料，不能互相替代。本文没有宣称恢复缺失的 `frontier_joint_study` 原工程，也没有把历史报告中的收益或速度数值写成本次成绩。

本轮的研究主线是：固定个人推荐底座，使用 **TabM 式参数高效集成**学习候选动作的净效用，再对同一模型做**首层实体投影因子化**，检验预测质量与推理效率。选择这条路线的依据是当前数据的结构、可识别的实验问题和可核验的实现边界，而不是论文发表时间或作者报告的排名。TabM 的结构与训练原则有正式会议论文和官方代码支持；因子化的研究动机参考 InferF，但实现范围显著较窄。[P01](#p01)、[P02](#p02)

清单中，1 项标为 `ADAPTED_IMPLEMENTATION`，1 项标为 `INSPIRED_SPECIALIZATION`，其余 13 项均标为 `NOT_IMPLEMENTED`。这三个标记分别表示“完成了项目适配实现”“实现了受其启发的限定机制”和“本轮没有实现”。文献纳入清单不等于运行了相应方法，更不等于复现了其论文结果。

## 2. 检索、核验与证据边界

本次围绕 2024—2026 年的四组候选查找原始来源：表格监督学习与基础模型、关系深度学习、推荐流匹配，以及多表推理优化。出版状态依据会议官方论文集、PMLR、Nature 或会议官方录用名单；作者 arXiv 页面用于版本、题名与技术摘要，作者仓库用于实现和版本说明。聚合站点只可能用于发现线索，未作为下表技术结论和出版状态的最终依据。

每行 CSV 记录原始来源、会议核验页、已核验的官方代码入口、数据需求、采用判断、实际实现状态和阅读深度。空的代码链接表示本次未核验该入口，不表示不存在代码。`verified_version_year` 指本表核验版本的年份；例如 FlowRec 的首版在 2025 年，当前核验版本为 2026 年修订的 v2。

阅读深度并不相同：TabM 核对了官方训练及推理说明；InferF 阅读了作者正文中问题定义、首层分解和成本讨论；FlowCF 阅读了先验、离散插值与推理段落。其他候选主要核对正式摘要、论文元数据、版本记录和相关官方文档。**本文没有声称逐页读完所有全文、安装全部软件或执行全部基准。** 选择与不选择的项目判断，在下文均作为本项目推论说明，不冒充论文结论。

### 2.1 已核验的 15 项清单

| 编号 | 方法或材料 | 已核验发表状态 | 与当前问题的联系 | 本轮状态 |
|---|---|---|---|---|
| P01 | TabM | ICLR 2025 正式论文 | 结构化动作效用的参数高效集成 | 专用适配实现 |
| P02 | InferF | SIGMOD 2026 官方录用；技术依据为作者预印本 | 重复实体参与多表连接后的推理复用 | 仅首层因子化专用实现 |
| P03 | RelBench | NeurIPS 2024 数据与基准论文 | 关系数据任务和比较规范 | 未实现 |
| P04 | 4DBInfer | NeurIPS 2024 数据与基准论文 | 构图、采样和关系模型比较 | 未实现 |
| P05 | RelGNN | ICML 2025 正式论文 | 面向关系结构的复合消息传递 | 未实现 |
| P06 | RelGT | ICLR 2026 正式论文 | 关系图的局部与全局注意力 | 未实现 |
| P07 | Relational Transformer（RT） | ICLR 2026 正式论文 | 跨数据库预训练与零样本迁移 | 未实现 |
| P08 | TabPFN Nature 版 | Nature，2025-01-08 | 预训练表格分类与回归 | 未实现 |
| P09 | TabICL v1 | ICML 2025 正式论文 | 表格分类的上下文学习 | 未实现 |
| P10 | TabICLv2 | ICML 2026 正式论文 | 可扩展的分类与回归上下文学习 | 未实现 |
| P11 | TabDPT | NeurIPS 2025 正式论文 | 真实表格预训练、检索上下文 | 未实现 |
| P12 | FlowCF | KDD 2025 正式论文 | 静态隐式交互的流匹配推荐 | 未实现 |
| P13 | FMRec | IJCAI 2025 正式论文 | 有序历史上的流匹配序列推荐 | 未实现 |
| P14 | FlowRec | arXiv v2，2026-09-20；未核实正式会议/期刊版本 | 行为先验与序列偏好流 | 未实现 |
| P15 | TabFM | arXiv v1，2026-09-29；未核实正式会议/期刊版本 | 较新的表格基础模型候选 | 未实现 |

这里的“未核实正式版本”是检索证据的范围，不等于断言该研究一定未被接收。RelGT、RT 和 TabICLv2 已有正式 2026 年论文页，不能沿用较早信息继续标为“仅预印本”。FlowRec 的当前题名与首版不同，属于同一 arXiv 记录，不能重复计数。[P06](#p06)、[P07](#p07)、[P10](#p10)、[P14](#p14)

## 3. 当前数据能支持哪些研究问题

本项目恢复的数据提供匿名用户、游戏目录、拥有与累计/近期游玩时长，以及有原始记录对应的好友关系。所选密集队列包含 4,372 名用户、59,199 条合格无向好友边和 2,932,131 个拥有关系；这些规模与来源对应关系已由本次独立数据审计复核。它们是关系和兴趣代理信号，不是实际共同活动的行为标签。详细证据见 [`ATTACHMENT_DATA_AUDIT_zh.md`](ATTACHMENT_DATA_AUDIT_zh.md) 与 `audit/data_restore.json`。

数据中没有可用于恢复真实逐次交互顺序的事件时间戳，也没有真实邀请接受、双方共同参与或合作满意度。共同拥有游戏和多人标签可用于候选资格判断，却不能证明两人已经合作、愿意合作或会同时在线。因此，本轮可以研究“真实关系与目录数据支撑的候选环境中，评分器能否学会显式模拟机制下的动作选择”；不能直接据此宣称线上共同活动提升或因果干预收益。

这一边界决定了方法的适配方式。静态表格回归、关系特征建模、静态协同过滤和重复计算优化都有可用输入；声称真实未来偏好变化的序列模型，以及依赖真实处理分配和结果的因果结论，仍缺必要观测。加入更复杂的模型不能补出这些标签。

## 4. 主线一：TabM 式联合效用评分

### 4.1 论文机制与选择理由

TabM 研究共享主体参数的多个 MLP 分支，使用分支相关的缩放和偏置形成参数高效集成。作者官方训练说明要求对每个分支的损失求平均，推理时再平均输出；“先平均预测再算训练损失”不是同一目标。[P01](#p01)

本项目将用户、伙伴、游戏、动作及可观察上下文组织成一行结构化输入，预测动作净效用。我们的判断是：这与表格监督学习的接口匹配，能够用有限参数和 CPU 训练预算检验多分支的作用；它还保留了可明确拆分的首层线性结构，便于把质量比较与同模型的推理优化衔接起来。这是本项目的路线判断，尚不能由论文排名推出在 TogetherPlay 上一定优于梯度提升树或普通 MLP。

### 4.2 本项目增加了什么

当前实现位于 `src/togetherplay/models.py`，完整说明见 [`FRONTIER_IMPLEMENTATION_zh.md`](FRONTIER_IMPLEMENTATION_zh.md)。在 TabM 式隐藏层和分支平均损失之外，项目增加了动作效用回归头、玩家交换及邀请方向交换约束，以及与候选和预算分配接口的连接。同一活动的两种玩家排列取平均，约束的是总预测效用的表示一致性，不要求双方真实体验相等。

这些内容应表述为场景适配。共享权重与分支缩放来自已有研究；玩家交换、动作协议、成本口径和分配流程属于本项目工程与研究设定。当前没有证据把这组组合包装为新的通用表格学习算法，也不能把普通多头 MLP 或若干完整独立网络直接改名为 TabM。

### 4.3 怎样才能支持有效性结论

比较必须固定个人底座、特征可见性、训练/验证划分、测试市场、候选集合、动作成本和分配器。强树模型与普通/对称 MLP 检验结构化输入上是否确有建模收益；单分支与多分支比较检验集成的贡献；参数量接近的独立集成检验共享参数是否划算。参数数目接近仍不代表计算或调参预算相等，因此实际训练时间、搜索次数及选择标准也需要保存。

同一评分模型分别应用于“只允许个人推荐”与“允许联合动作”的设置，可以帮助区分评分能力与动作空间扩大带来的收益。预测均方误差、排序指标、分配后的净效用是不同量；较低回归误差不自动等于较好的受约束决策。分支输出标准差也只是一种模型差异描述，未经校准不能直接称为置信区间。

## 5. 主线二：受 InferF 启发的首层因子化推理

### 5.1 可复用的计算

InferF 讨论连接结果中同一实体反复出现时的模型推理冗余，并通过表达式分解与执行计划选择复用计算。其成本讨论也说明，把所有计算都下推到基础表并不必然最快；实体规模、连接后的行数、投影宽度和物化成本会影响结果。[P02](#p02)

在本项目中，一个用户会与多个好友和游戏组成候选，同一游戏、动作也会反复出现。对首层仿射变换按输入来源分块，有

\[
W x+b=W_u x_u+W_v x_v+W_g x_g+W_a x_a+W_c x_c+b.
\]

固定的实体投影可以预先计算，候选相关的上下文仍逐候选计算；全部分块相加后才应用非线性。这是代数上的精确重排，不能把每项分别通过 ReLU 后相加。对称方向、分支缩放、标准化和偏置也必须包含在同一语义中。当前实现见 `src/togetherplay/factorized.py`；这些具体约束和缓存失效检查属于本项目实现说明，而非声称完整实现 InferF。[`实现说明`](FRONTIER_IMPLEMENTATION_zh.md)

### 5.2 本轮没有覆盖的系统工作

本轮没有实现 InferF 的声明式表达式系统、任意模型优化、通用连接计划搜索、贪心/遗传优化器或 Velox 集成。也没有由此得到分布式 Spark 执行、数据库内推理或任意神经网络都可因子化的结论。首层可拆分不意味着后续的非线性层可以同样分解。

速度测量应先检查同模型输出误差、候选排序、最终动作与预算/冲突约束，再讨论收益。评分阶段耗时、候选构造至分配的端到端耗时、缓存建立时间、热缓存与冷缓存、缓存内存，应分别记录。同样的精度、批量、线程和候选输入是必要条件。即使复用了乘法，较小工作负载上也可能被索引、内存访问或缓存建立抵消；如果实测没有收益，就应报告没有收益，不搬用原论文的加速数值。

## 6. 其他前沿路线的适配与暂不采用原因

### 6.1 关系深度学习：有可用结构，需要独立比较

RelBench 为多表预测提供数据与任务基准；4DBInfer 进一步组织构图、采样与模型选择。RelGNN 面向关系图的多对多结构设计复合消息传递。RelGT 将类型、结构、时间等信号加入关系图 Transformer；RT 则探索跨数据库预训练和对新任务的迁移。这些方向覆盖不同层次，不能因为都使用“关系”一词就当作同一方法。[P03](#p03)—[P07](#p07)

当前用户、好友、拥有和游戏目录确实能组成关系表或异质图。我们的判断是，这些方法适合作为后续编码器研究，但本轮同时更换图编码器、评分器和动作空间，会使收益归因变得困难。若比较关系模型，平铺表格基线也应获得同样允许使用的邻域信息，或单独标明额外信息的贡献。现有 LightGCN 不等同于 RelGNN、RelGT 或 RT，不能使用这些名称报告其结果。

缺少事件时间不使所有静态关系建模失效，却限制了对 RelGT 时间机制的真实评价。RT 的跨库预训练还需要核对预训练权重、任务映射及数据污染风险；本轮没有加载这类模型，也没有进行零样本迁移试验。

### 6.2 表格基础模型：有效候选，但训练范式和成本不同

Nature 版 TabPFN 使用合成任务预训练支持分类与回归；原论文重点测试较小数据表。TabICL v1 面向分类，而已正式发表的 TabICLv2 同时支持分类与回归，并改进预训练和扩展性。TabDPT 采用真实表格预训练和检索上下文。TabFM 是本次核验到的较新预印本，采用结构因果模型生成任务进行大规模预训练。[P08](#p08)—[P11](#p11)、[P15](#p15)

这些模型在目标接口上有真实适配可能，特别是支持回归的版本。不能把 TabICL v1 的能力限制推广到 v2；也不能把 TabPFN 原论文的实验样本范围当作核验日所有软件版本的硬限制。当前 TabDPT 官方仓库已经包含后续版本，因此复现实验必须固定版本与权重，而非只写一个包名。[P09](#p09)、[P10](#p10)、[P11](#p11)

本轮暂不加载这些预训练模型，是为了优先完成固定主线和可控的 CPU 实验，并非已经证实它们效果较差或无法使用 CPU。后续合理比较需独立记录预训练知识、上下文抽样、检索、集成次数、预处理、内存、预测时间与调参时间。一个冻结基础模型与一个从头训练的小模型使用了不同计算来源；两者均可有价值，但预算说明不能省略。

TabFM 预训练中使用结构因果模型，只说明合成任务的生成方式；它不会自动给 Steam 邀请行为带来可识别的因果效应。其规模和作者基准排名也不构成本项目适配有效的证据。[P15](#p15)

### 6.3 推荐流匹配：静态协同过滤与序列推荐需分开

FlowCF 面向二值隐式交互矩阵，使用行为先验和离散插值学习流匹配推荐；**真实事件时间顺序不是它的必要输入。** 因此，不能以本项目缺少时间戳为由排除 FlowCF。它可以成为个人推荐底座的后续替代对照；本轮暂不采用，是因为固定 LightGCN 更有利于隔离联合效用评分器的贡献，而且 FlowCF 本身不是邀请接受、双方体验和预算分配的完整模型。[P12](#p12)

FMRec 与 FlowRec 则针对用户有序历史上的后继物品推荐。当前累计游玩时长、近期时长和拥有快照无法还原真实的事件次序。按游戏 ID、文件行号或累计时长排序，得到的是人为顺序，不能支撑真实偏好演化或未来预测结论。本轮不实施这两条序列路线；补齐可信事件日志和时间切分后，才有依据研究其价值。[P13](#p13)、[P14](#p14)

## 7. 实验解释仍需保留的缺口

**模拟与真实行为。** 真实好友和拥有记录为环境提供结构，邀请、参与、共同体验和效用仍由显式模拟器产生。隐藏状态可以用于生成标签或计算评估真值，不能进入评分器可观察输入。本项目的结果首先是所列模拟假设下的结果；更换模型不消除这个范围。

**随机种子与条件不确定性。** 本文的文献核验不补充任何训练种子。最终证据必须区分底座初始化、评分器初始化、模拟场景和抽样种子。固定一个底座，仅改变评分器种子，不能称为多个完整独立流水线重复。对同一次训练后的测试市场做配对 bootstrap，估计的是条件于该模型和测试生成机制的不确定性；它不代替多次独立训练，也不代表真实总体的外推区间。实际覆盖以最终保存的配置、权重与运行日志为准。

**时间与泛化对象。** 静态交互随机留出可评价静态关系恢复，不能称为真实未来预测。已知用户之间未观察共同反馈的好友对，与新用户冷启动、未知好友关系发现是不同问题。各场景的已知关系、可见反馈和测试身份应单独说明。[`数据审计`](ATTACHMENT_DATA_AUDIT_zh.md)

**因果效果。** 模拟动作反事实可以验证算法是否按设定工作，却不能识别现实中邀请相对于不邀请的平均处理效应。缺少真实处理分配、真实结果和可辩护的识别设计时，不应把离线净效用差直接写成线上因果提升。

**效果与计算归因。** TabM 的质量变化、联合动作空间的收益、以及同一模型因子化后的性能变化应分别报告。新模拟器与旧记录协议未完全一致时，历史数值只能保留为历史材料。完整恢复证据与本轮训练结果的区别见 [`HISTORICAL_REPRODUCTION_zh.md`](HISTORICAL_REPRODUCTION_zh.md)。

## 8. 原始来源目录

以下链接均用于核验对应材料。作者完整名单、版本说明、数据要求和实现状态见 CSV；文中对项目适配的判断由本项目负责。

<a id="p01"></a>
**P01 — TabM.** Gorishniy, Kotelnikov, Babenko. *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. ICLR 2025。[正式会议页](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html)；[作者代码与训练说明](https://github.com/yandex-research/tabm)。

<a id="p02"></a>
**P02 — InferF.** Chowdhury et al. *InferF: Declarative Factorization of AI/ML Inferences over Joins*. 2025-11-25 作者预印本；SIGMOD 2026 录用已核实。[作者版本](https://arxiv.org/abs/2511.20489)；[作者正文](https://arxiv.org/html/2511.20489v1)；[SIGMOD 官方录用名单](https://2026.sigmod.org/sigmod_papers.shtml)。

<a id="p03"></a>
**P03 — RelBench.** Robinson et al. *RelBench: A Benchmark for Deep Learning on Relational Databases*. NeurIPS 2024 Datasets and Benchmarks。[正式会议页](https://proceedings.neurips.cc/paper_files/paper/2024/hash/25cd345233c65fac1fec0ce61d0f7836-Abstract-Datasets_and_Benchmarks_Track.html)；[作者仓库](https://github.com/stanford-star/relbench)。

<a id="p04"></a>
**P04 — 4DBInfer.** Wang et al. *4DBInfer: A 4D Benchmarking Toolbox for Graph-Centric Predictive Modeling on RDBs*. NeurIPS 2024 Datasets and Benchmarks。[正式会议页](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2fd67447702c8eff5683dda507a1b0a2-Abstract-Datasets_and_Benchmarks_Track.html)；[官方工具箱](https://github.com/awslabs/multi-table-benchmark)。

<a id="p05"></a>
**P05 — RelGNN.** Chen, Kanatsoulis, Leskovec. *RelGNN: Composite Message Passing for Relational Deep Learning*. ICML 2025，PMLR 267:8296–8312。[正式会议页](https://proceedings.mlr.press/v267/chen25ad.html)；[作者仓库](https://github.com/snap-stanford/RelGNN)。

<a id="p06"></a>
**P06 — RelGT.** Dwivedi et al. *Relational Graph Transformer*. ICLR 2026。[正式会议页](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fa1ef43326cfb8a808c0649708187f2a-Abstract-Conference.html)；[作者预印本](https://arxiv.org/abs/2505.10960)。

<a id="p07"></a>
**P07 — RT.** Ranjan et al. *Relational Transformer: Toward Zero-Shot Foundation Models for Relational Data*. ICLR 2026。[正式会议页](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7107d4d2e837bde2171c6b71b5bde954-Abstract-Conference.html)；[作者仓库](https://github.com/snap-stanford/relational-transformer)。

<a id="p08"></a>
**P08 — TabPFN.** Hollmann et al. *Accurate predictions on small data with a tabular foundation model*. Nature 637:319–326，2025。[正式期刊页](https://www.nature.com/articles/s41586-024-08328-6)；[作者项目页](https://priorlabs.ai/tabpfn-nature/)。

<a id="p09"></a>
**P09 — TabICL v1.** Qu, Holzmüller, Varoquaux, Le Morvan. *TabICL: A Tabular Foundation Model for In-Context Learning on Large Data*. ICML 2025，PMLR 267:50817–50847。[正式会议页](https://proceedings.mlr.press/v267/qu25d.html)；[作者仓库](https://github.com/soda-inria/tabicl)。

<a id="p10"></a>
**P10 — TabICLv2.** Qu, Holzmüller, Varoquaux, Le Morvan. *TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model*. ICML 2026，PMLR 306:102477–102555。[正式会议页](https://proceedings.mlr.press/v306/qu26a.html)；[作者预印本](https://arxiv.org/abs/2602.11139)；[官方仓库](https://github.com/soda-inria/tabicl)。

<a id="p11"></a>
**P11 — TabDPT.** Ma et al. *TabDPT: Scaling Tabular Foundation Models on Real Data*. NeurIPS 2025。[正式会议页](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fc0e3f908a2116ba529ad0a1530a3675-Abstract-Conference.html)；[作者推理仓库及版本说明](https://github.com/layer6ai-labs/TabDPT-inference)。

<a id="p12"></a>
**P12 — FlowCF.** Liu, Zhang, Wang, Ying, Caverlee. *Flow Matching for Collaborative Filtering*. KDD 2025；DOI:10.1145/3711896.3736967。[作者版本](https://arxiv.org/abs/2502.07303)；[KDD 官方列表](https://kdd.org/kdd2025/research-track-papers-2/)；[作者代码](https://github.com/chengkai-liu/FlowCF)。

<a id="p13"></a>
**P13 — FMRec.** Liu et al. *Flow Matching Based Sequential Recommender Model*. IJCAI 2025:3108–3116；DOI:10.24963/ijcai.2025/346。[正式会议页](https://ijcai.org/proceedings/2025/346)；[作者代码](https://github.com/FengLiu-1/FMRec)。

<a id="p14"></a>
**P14 — FlowRec.** Li et al. *FlowRec: Prior-Informed Flow Matching for Efficient Sequential Recommendation Generation*. arXiv:2508.17618v2，2026-09-20。首版 2025-08-25 题名为 *Preference Trajectory Modeling via Flow Matching for Sequential Recommendation*。[作者版本及提交历史](https://arxiv.org/abs/2508.17618)。

<a id="p15"></a>
**P15 — TabFM.** Kong et al. *TabFM: A Zero-Shot Foundation Model for Tabular Data*. arXiv:2609.37959v1，2026-09-29。[作者版本](https://arxiv.org/abs/2609.37959)。
