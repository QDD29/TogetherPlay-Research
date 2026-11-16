# 游戏社交属性的几何与结构方法调研

日期：2026-11-15。目标是寻找具有真实数学操作、适合课堂讲解的替代方法，而非给神经网络换名字。本报告只做文献调研与方案设计；旧工程只读，没有训练、教师调用或界面开发。所有建议均保留“游戏—玩伴联合推荐”，删除共同空闲时间、协商与市场排程。以下把已有论文结果与本项目拟议迁移明确区分。

## 1. 推荐次序

**首选最优传输，其次选择真正的 sheaf 一致性或超维符号计算，三者只选一个作为主技术。** 若更重视可验证的“好友解锁游戏玩法”故事，组合可供性与显式协同项比持久同调更贴题。Tensor Train 可作为代数路线，但需要承认它本质上仍是低秩多路交互，不应包装成量子计算。

| 候选 | 本项目输入 → 输出 | 实际替换模块 | 能展示的真实操作 | 是否神经网络 | 可行性与判断 |
|---|---|---|---|---|---|
| 非平衡／部分最优传输 | 游戏需求分布＋本人和好友能力分布 → 运输计划、未满足需求、匹配代价 | 替换黑盒社交残差评分 | 某好友的“耐心指导／信息交流”质量被分配到哪些游戏机制；换好友重算流量 | 经典求解器不是 NN | **首选**；小矩阵、GPU 可做，解释对象与任务紧密相关 |
| Fused GW | 游戏机制图＋玩家能力／协同图 → 同时尊重语义和结构的耦合 | 替换 OT 代价，增加结构匹配 | 显示“侦察—指挥—执行”关系是否与游戏机制图对应 | 经典 FGW/FUGW 非 NN；ULOT 是 NN | 只有存在可信结构时升级；不能为用 GW 人造图 |
| Cellular sheaf 一致性 | 玩家局部能力／风格、游戏接口、非平凡映射 → 最小协调失配能量及分解 | 替换平均好友聚合或关系距离 | 不同角色通过不同映射进入同一接口；求线性方程，定位不一致边 | 固定映射＋二次优化非 NN；Sheaf4Rec 是 NN | **探索性第二选择**；数学故事强，建模最难；单边距离不够 |
| Hyperdimensional computing / VSA | 游戏语义 token＋好友关系 token → 可绑定、可解绑定的社交版本向量与分数 | 替换 embedding 拼接与 MLP | binding、bundling、角色置换、解绑定检索；换好友只替换一个绑定项 | 固定随机码＋原型／ridge 非 NN | **工程稳妥的非 NN 备选**；推荐已有 HyperRec 先例，不能声称首次 |
| 组合可供性＋子模／超模分解 | 玩法需求与玩家属性集合 → 被解锁玩法、协同／冲突贡献 | 替换经验线性效用公式 | 执行 AND/OR、计算离散二阶差分、识别替代与互补 | 显式规则＋受限回归非 NN | **最贴题的可解释备选**；不能强行假设所有价值都子模 |
| Tensor Train / MPS | 用户、游戏、好友和关系的局部特征 → 张量收缩分数 | 替换表格评分器 | 逐个收缩 tensor core、替换好友 core 输入、查看 bond rank | 可为非 NN 张量回归；也可嵌入 NN | 条件保留；三路小数据可能 CP/FM 更简单，不讲量子加速 |
| 持久同调 | 有意义的大型局部交互图／点云 → persistence diagram 与拓扑特征 | 只能补充结构特征 | 逐阈值观察连通分量／环出生死亡 | PH 本身非 NN；分类器可 NN/非 NN | **否决为本题主线**；单好友三元组拓扑太贫乏 |
| HodgeRank | 独立配对偏好边流 → 全局排序＋循环残差 | 教师配对标签审计或排序聚合 | 显示 A>B、B>C、C>A 的循环并投影到可排序部分 | 线性代数非 NN | 可做小型审计附件；已有标量分数作差时循环恒为零 |

“技术新颖”在本项目中应理解为课程应用具有不同的计算机制，不等于基础数学是 2026 年发明。2024–2026 文献用于确认当前进展和边界，不能因方法最近又有新论文，就把经典原理说成新原理。

## 2. 首选方案：好友改变游戏可实现体验的最优传输

### 2.1 具体建模与计算

用一次离线 LLM 语义抽取，把游戏描述整理为少量机制需求，例如“信息交流、探索、精确操作、教学、角色互补”；给每项需求一个非负重要度，形成 `b_g`。本人和好友的训练期历史与冻结画像形成能力／偏好支持质量 `a_{u,v}`。输入不能只是好友 ID 或一个亲密分数，否则 OT 没有可运输的语义对象。

`C_ij` 表示支持属性 i 满足机制需求 j 的失配代价；需源自共享语义空间、明确的兼容字典或训练集拟合，不能用本条目标分数反推。推荐不要求好友越像自己越好：本人擅长操作、好友擅长解释，可能共同覆盖不同需求。

一个经典非平衡 OT 形式是：

\[
\min_{P\ge0}\langle C,P\rangle
+\varepsilon\sum_{ij}P_{ij}(\log P_{ij}-1)
+\tau_a\operatorname{KL}(P\mathbf1\|a_{u,v})
+\tau_b\operatorname{KL}(P^\top\mathbf1\|b_g).
\]

`P` 是非负运输计划。它允许供给与需求总量不同，不强迫所有兴趣／能力都找到对应。KL 是软边际惩罚，所以此式允许质量增减；它不保证物理意义上的严格容量，也不能把每个正流量解释成真实可执行行为。若课堂需要“能力不能凭空产生、需求不能被过量满足”，应改为**带容量的部分／半松弛 OT**：`P1≤a`、`Pᵀ1≤b`，并对未满足需求加罚。两个形式都可行，但不能混称。

保持同一游戏的需求量、量纲、正则化和代价定义一致，分别求 `P(u,g,∅)` 与 `P(u,g,v)`；用未满足需求、语义失配及覆盖收益作为社交属性，再校准到统一体验尺度。**不要直接把含熵项的优化目标称作用户满意度**，也不要独立归一化独玩与共玩总能力后又声称保留了“多一个人带来更多供给”。

示例可以清楚展示三步：游戏需要信息交流与操作支持；本人只充分覆盖操作；换成善于交流的好友后，运输矩阵中信息交流需求得到支持，而仅操作相似的好友不能填补缺口。此处是在匹配语义能力与玩法需求，推荐对象仍是 `(game,friend)`，不是安排人员时间或市场资源。

### 2.2 是否需要 Gromov–Wasserstein

普通 OT 适用于两边共享语义或可直接定义跨域代价的情况。GW 比较两边内部关系结构；FGW 同时比较节点属性和内部结构。这是有实质差别的升级，不是 OT 的更炫名称。经典 [FGW, ICML 2019](https://proceedings.mlr.press/v97/titouan19a.html) 和 [FUGW, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/8906cac4ca58dcaf17e97a0486ad57ca-Abstract-Conference.html) 已给出相应方法。

只有游戏真的包含可信的机制关系，例如“侦察提供信息→决策→执行”，玩家属性之间也存在可解释关系，才构造内部代价 `D_g,D_{u,v}` 并加入

\[
\sum_{i,k,j,l}|D_{u,v}(i,k)-D_g(j,l)|^2P_{ij}P_{kl}.
\]

若数据只是 8 个独立标签和两个玩家，结构项可能完全是人为装饰，FGW 应降为对照或取消。FGW 非凸，局部求解和初始化敏感性需要如实记录，不能宣称全局最优。

### 2.3 最新进展与工程边界

2025 ICML 的 **Joint Metric Space Embedding by Unbalanced OT with GW Marginal Penalization** 研究异质数据到共同度量空间的无监督对齐，并提供数值优化；不是普通 MLP。可借跨域几何建模，但本题若本来共用一套语义标签，则没有必要照搬其更复杂问题。[正式论文](https://proceedings.mlr.press/v267/beier25a.html)。

2025 NeurIPS 的 **ULOT** 用神经网络预测 FUGW 计划，属于摊销求解，不能写成非神经算法；小矩阵本项目优先直接求解。[正式论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/873fd89b3e4db1f6242c2333673e104d-Abstract-Conference.html)。

可参考 [FUGW 作者 GPU 求解库](https://github.com/alexisthual/fugw)、[POT 原工具论文](https://www.jmlr.org/papers/v22/20-451.html) 与[当前 API](https://pythonot.github.io/all.html)。有 PyTorch backend 不代表每个具体 solver 都端到端 GPU；实施前应检查调用路径。小规模也可用 PyTorch 在 CUDA 上实现 log-domain Sinkhorn 或固定迭代求解，所有初始化 seed17。这里未安装或跑通这些库，不能声称已验证兼容当前环境。

必要对照：标签余弦／加权欧氏距离、直接覆盖规则、balanced OT、unbalanced/partial OT、去结构的 FGW、同语义输入的 TabM。若 OT 不胜过简单覆盖，仍可报告其解释与结构表现，但不能宣称性能提升。

## 3. Sheaf：不同角色不必相同，但必须在游戏接口上兼容

### 3.1 非神经实现到底是什么

Cellular sheaf 给每个节点一个局部向量空间，给每条边一个共享接口空间，并给两端各自到接口的 restriction map。对边 `e=(i,j)`：

\[
(\delta_gx)_e=R^g_{i\to e}x_i-R^g_{j\to e}x_j,\qquad
E_g(x)=\|\delta_gx\|_W^2=x^TL_gx.
\]

这里“好友作为游戏属性”体现为：同一个人的局部属性在不同游戏中通过不同 `R^g` 暴露。例如合作解谜需要“一方解释”与“另一方理解”的接口兼容，竞技游戏需要不同接口；不是要求两个人的原始向量相同。

推荐实现是固定、可审计、非平凡的映射，加入画像锚点和游戏目标后解二次优化：

\[
\min_x\|\delta_gx\|_W^2+\lambda\|A(x-\bar x_{u,v})\|^2,
\quad B_gx=d_g.
\]

`B_gx=d_g` 表示必须保持的目标或界面约束；`A` 限制画像偏离。求解可用 CUDA 稠密线性代数，并报告每个接口的不一致与画像调整量。若模型把所有画像自由改为零以得到一致，毫无推荐意义；固定锚或约束是必需的。可允许游戏有少量固定角色映射，并比较不同合法映射，但不扩展到全局人员排程。

### 3.2 能展示的数学操作与不能偷换的概念

- 显示玩家向量、两端不同的映射矩阵以及映射后的公共接口值。
- 把同一好友放入不同游戏，实际改变 `δ_g`，观察最小能量和冲突接口变化。
- 与全部 restriction maps 为单位阵的退化模型比较，证明不是普通图平滑换名。
- 同时展示“能量很小但目标也未达成”的反例，说明一致性不等于高体验。
- 不把非零残差直接称为 `H¹`、拓扑障碍或社会矛盾；若没有构造完整上链复形并计算对应上同调，称“接口失配能量”即可。

只有两个玩家、一条边且固定向量时，计算退化为 `||Rx_u-Sx_v||²`，可以称 sheaf 特例，但不能宣称获得了丰富的局部到整体拓扑推理。想把 sheaf 作为主线，需要多个有语义的接口／机制节点、实际不同的映射及约束传播；不应为了产生环而伪造关系。

### 3.3 文献定位与判断

理论基础是 Hansen 与 Ghrist 的 **Toward a Spectral Theory of Cellular Sheaves**（2019，预印本 2018）及 **Opinion Dynamics on Discourse Sheaves**（2021，预印本 2020），分别提供 sheaf Laplacian 与局部表达／一致性动力学。[作者理论全文](https://jakobhansen.org/publications/spectralsheaves.pdf)；[正式应用论文](https://epubs.siam.org/doi/10.1137/20M1341088)。

2026 的 Bosca 与 Ghrist **Selective Adaptation of Beliefs and Communication on Cellular Sheaves** 引入固定某些方向、只允许部分适应，并讨论避免平凡通信映射的退化；很适合作为“画像不能任意改写”的现代数学动机，但其结论不自动保证本项目推荐质量。[作者预印本](https://arxiv.org/abs/2601.22431)。

**Sheaf4Rec** 预印本为 2023／2024，2025 年有正式出版记录，明确是 Sheaf Neural Networks，不是非神经推荐。**Neural Sheaf Diffusion** 也明确属于 GNN 路线。[Sheaf4Rec 原文](https://arxiv.org/abs/2304.09097)、[2025 作者机构记录](https://iris.uniroma1.it/handle/11573/1741348)、[NSD 原文](https://arxiv.org/abs/2202.04579)。

判断：数学辨识度最高，但“兼容＝好玩”的代理假设最强。若现有数据无法支持角色映射，不推荐主推；若能从游戏机制可靠构建 4–8 个接口，则值得做小型案例与对照，不能直接承诺比 TabM 好。

## 4. 超维符号计算：把好友属性绑定到游戏上

HDC／VSA 用高维随机向量表达符号。典型操作包括逐维乘积或 XOR 的 binding、求和或多数投票的 bundling、通过置换区分角色。可固定 seed17 建立语义码本，编码游戏机制和好友属性，而不训练深层网络。

示意编码：

\[
H(g,v)=H_g+\alpha\,[\rho_G(H_g)\odot\rho_F(H_{uv})]+\beta H_{uv}.
\]

应对机制 token 与属性 token 采用共享、结构化编码；角色置换用于区分游戏和好友。纯随机 ID 的绑定没有语义泛化，未见好友只能产生新随机码，这不满足任务目标。可用 GPU 原型累计、关联记忆或 ridge 回归将社交版本向量映射到教师标签，不必加 MLP。

课堂可直接演示：将“合作解谜”与“耐心解释者”绑定；移除或替换好友项；用已知角色码进行解绑定，再从码本最近邻检索被绑定属性。解绑定在叠加与噪声下是近似恢复，不能宣称无损可逆。它不是只把两个向量拼接，也不是量子计算。

**HyperRec: Efficient Recommender Systems with Hyperdimensional Computing**（Guo et al., ASP-DAC 2021）已有用户、物品与评分的高维二值编码、binding/bundling 和基于距离的推荐。注意这是超维计算 HyperRec，不是同名的 sequential hypergraph 项目。[作者全文](https://acsweb.ucsd.edu/~sasalama/papers/HyperRec.pdf)。实现可参考 **Torchhd**（JMLR 2023）及[原仓库](https://github.com/hyperdimensional-computing/torchhd)。

新近 **Computing With Residue Numbers in High-Dimensional Representation**（Kymn et al., Neural Computation 37:1–37, 2025；2024 在线）展示数值的超维代数操作，可作为近年发展，不建议在本题再叠加剩余数系统，因为评分属性并不需要大动态范围整数运算。[作者稿](https://www.rctn.org/bruno/papers/kymn_residue_NECOreprint.pdf)。

判断：非 NN、GPU 友好、课堂操作明确，工程风险低于 sheaf。但维数可能达数千，不能把“不深”误说成“零成本”；需要按不同 D 报告精度、内存和解绑定误差。必要对照是 HDC 仅 bundling、不做 binding，以及同信息 FM／TabM；如果只有随机 ID，否决该实现。

## 5. 组合可供性与子模／超模结构

“可供性”在这里具体指：游戏提供某玩法，但只有用户与好友具备相应组合属性时，玩法才成为可实现体验。例子是信息互补、角色分工、教学与被教学；不是给普通特征取新名字。

可把需求和支持属性写成一组可审计布尔／软规则：`game_requires_information_split AND u_explains AND v_listens` 激活“有效信息协作”；`u_prefers_exploration AND v_forces_speedrun` 激活冲突。LLM 只离线抽取语义事实／候选规则，规则执行与计分由确定性程序完成。

一个可学习的集合函数是：

\[
F_g(S)=\sum_k w_{gk}\min\{1,\sum_{a\in S}c_{ak}\}
+\sum_{i<j}\eta_{gij}\mathbf1[i,j\in S]
-\sum_m\gamma_{gm}\mathbf1[\text{conflict}_m(S)].
\]

第一项为非负权重下的覆盖，呈边际递减；正二阶项产生协同互补，通常是超模部分；冲突可以使总函数非单调。`S` 可以是本人和候选好友的语义属性集，而非必须选择多人团队。拟合用训练标签的稀疏／受限回归，GPU seed17；不要把公式权重手写后又让教师按同一公式生成答案，否则只是自我验证。

可展示离散二阶差分 `F(A+i+j)-F(A+i)-F(A+j)+F(A)`：正值表示这两个属性在游戏中互补，负值表示替代或冲突。它比“好友平均相似度”更直接解释为什么换人改变体验。

**Bai & Bilmes, ICML 2018** 研究 submodular+supermodular 的 BP 分解；**Narang et al., UAI 2024** 进一步研究交互反馈下 BP／弱子模优化。[2018 正式论文](https://proceedings.mlr.press/v80/bai18a.html)；[2024 正式论文](https://proceedings.mlr.press/v244/narang24a.html)。它们说明协同不应硬塞进纯子模性。若引入负效用或不满足单调性，不能直接援用经典贪心近似保证；当前单好友候选枚举也无需优化器。

**CRAFT, NeSy 2025** 用神经符号框架进行视觉功能可供性 grounding，提供从属性到功能的近邻思想，但其原方法含视觉／语言学习部分，不能称全流程非 NN，也不是游戏推荐论文。[正式论文](https://proceedings.mlr.press/v284/chen25a.html)。本项目拟议的是离线语义抽取之后的显式组合执行，并不照搬 CRAFT。

判断：课程叙事非常贴题，技术新颖程度来自可操作的组合结构而非最新模型名；风险是规则过多、人工先验过强。保留少量有证据的机制，报告覆盖率、冲突例子、留出组合泛化，以及与纯覆盖和无协同项的对照。

## 6. Tensor Train 和量子启发：能做，但不夸大

经典 Tensor Train／MPS 把高阶系数张量分解成若干小 core。对局部特征 `φ_u,φ_g,φ_v`，计算：

\[
\hat y=\sum_{i,j,k}G_1[i]G_2[j]G_3[k]\,\phi_u(i)\phi_g(j)\phi_v(k).
\]

矩阵链的中间维数是 bond rank；其决定压缩程度与交互表达能力。可以用 GPU 交替最小二乘／局部优化拟合，不需要神经激活层；也可以用梯度训练，但这不会自动变成量子算法。带更多局部机制／关系特征时可扩展链长，然而特征顺序会影响有限 rank 下的表达，应预设并做置换敏感性。

课堂可显示替换好友只改变一个局部输入、前缀收缩可复用、参数量如何随 rank 增长；展示 rank 截断误差。这比“量子叠加让用户同时喜欢多款游戏”一类比喻准确。

基础为 **Oseledets, Tensor-Train Decomposition, SIAM J. Scientific Computing 2011**，以及 **Stoudenmire & Schwab, Supervised Learning with Tensor Networks, NIPS 2016**。[正式 TT 论文](https://epubs.siam.org/doi/10.1137/090752286)；[2016 会议全文](https://papers.nips.cc/paper_files/paper/2016/file/5314b9674c86e3f9d1ba25ef9bb32895-Paper.pdf)。

**Harvey, Yeung & Meichanetzidis, Sequence processing with quantum-inspired tensor networks, Scientific Reports 2025** 探索复数／酉结构和组合性；论文任务是序列处理，不能据此声称游戏推荐量子优势。[正式论文](https://www.nature.com/articles/s41598-024-84295-2)。

判断：本项目若仅三个实体和少量样本，CP／FM 更自然，TT 增加的故事可能大于必要性。若决定选此路，名称用“张量网络的组合推荐”，不使用量子硬件、量子并行加速或物理纠缠的性能宣称。必须比较 CP／FM 与不同 bond rank；它不应替代全部公开数据处理链。

## 7. 拓扑方法的适用与否决

### 7.1 持久同调

**PHLP: Sole Persistent Homology for Link Prediction**（You, Heo & Jung，2024 预印本）用局部子图、filtration 和 PH 特征做链路预测，可不使用 GNN。[作者论文](https://arxiv.org/abs/2404.15225)。**Frequent subgraph-based persistent homology for graph classification**（2025-12-31 预印本；2026 有期刊记录）把频繁子图用于 filtration，分别讨论 PH+普通 ML 和 PH+GNN。[作者预印本](https://arxiv.org/abs/2512.24917)。

这说明 PH 并非只能包在神经网络里，但本题推荐一个好友时，`u,g,v` 三个节点几乎没有足够拓扑变化；一个三角形的出现也常只是“好友也玩该游戏”的重复表达。若从全体用户和游戏构建大局部图，可产生拓扑特征，却主要回答邻域结构而非具体好友如何改变玩法。

因此否决 PH 为主技术。只有实际拥有大规模、有意义且无测试泄漏的局部共玩图，才能考虑作为辅助特征；filtration 的定义必须能解释，不能看到结果后挑阈值。图有环也不等于人际协同或真实因果效应。

### 7.2 HodgeRank 更适合作为教师审计

**Jiang, Lim, Yao & Ye, Statistical ranking and combinatorial Hodge theory, Mathematical Programming 2011** 将配对偏好边流分解为全局梯度排序与循环部分，可通过线性最小二乘求解。[作者全文](https://www.web.stanford.edu/~yyye/hodgeRank2011.pdf)。

若一次离线生成批次中，教师对候选对分别给出偏好，可以发现循环：A 优于 B、B 优于 C、C 优于 A。将循环残差单列，有助于解释“没有一个无矛盾标量排名”。但若先生成每个候选的标量 `y_i`，再令所有 `d_ij=y_i-y_j`，三角循环和必为零；此时再做 HodgeRank 只是重新求回分数，不能宣传揭示隐藏拓扑。

判断：适合作为小型数据质量附件，不适合作为“好友成为物品属性”的核心评分器。它无法仅凭未标注新组合的图结构自动得到体验值。

## 8. 一手参考文献清单与新旧边界

| 年份 | 一手来源 | 本题可借与不能借 |
|---|---|---|
| 2019（预印本 2018） | Hansen & Ghrist, [Toward a Spectral Theory of Cellular Sheaves](https://arxiv.org/abs/1808.01513) | Sheaf 的谱与线性代数基础；不是游戏推荐效果证据 |
| 2021（预印本 2020） | Hansen & Ghrist, [Opinion Dynamics on Discourse Sheaves](https://epubs.siam.org/doi/10.1137/20M1341088) | 局部表达／接口；不能把动力学直接当真实玩家心理 |
| 2026，预印本 | Bosca & Ghrist, [Selective Adaptation of Beliefs and Communication on Cellular Sheaves](https://arxiv.org/abs/2601.22431) | 固定方向与避免退化；未证明本任务有效 |
| 2023/2024 预印本、2025 正式记录 | Purificato et al., [Sheaf4Rec](https://iris.uniroma1.it/handle/11573/1741348) | 直接推荐先例；明确是 NN |
| 2022，预印本／ICML 路线 | Bodnar et al., [Neural Sheaf Diffusion](https://arxiv.org/abs/2202.04579) | 非平凡 sheaf 的神经扩散；不是非 NN |
| 2019，ICML | Vayer et al., [Optimal Transport for structured data with application on graphs](https://proceedings.mlr.press/v97/titouan19a.html) | FGW 的属性＋结构匹配；无需凭空造图 |
| 2022，NeurIPS | Thual et al., [Aligning individual brains with fused unbalanced Gromov Wasserstein](https://proceedings.neurips.cc/paper_files/paper/2022/hash/8906cac4ca58dcaf17e97a0486ad57ca-Abstract-Conference.html) | FUGW 与异质量匹配；原应用脑表面，不是推荐 |
| 2025，ICML | Beier et al., [Joint Metric Space Embedding by Unbalanced OT with GW Marginal Penalization](https://proceedings.mlr.press/v267/beier25a.html) | 新近非神经优化／几何方向；异域嵌入并非本题必需 |
| 2025，NeurIPS | Mazelet, Flamary & Thirion, [Unsupervised Learning for OT plan prediction between unbalanced graphs](https://proceedings.neurips.cc/paper_files/paper/2025/hash/873fd89b3e4db1f6242c2333673e104d-Abstract-Conference.html) | 最新摊销 FUGW；明确是 NN，不能偷换分类 |
| 2021，JMLR | Flamary et al., [POT: Python Optimal Transport](https://www.jmlr.org/papers/v22/20-451.html) | 可用经典优化工具；需逐 solver 核实 GPU 路径 |
| 2021，ASP-DAC | Guo et al., [HyperRec](https://acsweb.ucsd.edu/~sasalama/papers/HyperRec.pdf) | 非神经 HDC 推荐直接先例；不是新发明 |
| 2023，JMLR | Heddes et al., [Torchhd](https://www.jmlr.org/papers/v24/23-0300.html) | PyTorch 的 HDC 工具；使用 PyTorch 不代表模型是 NN |
| 2025，Neural Computation；2024 在线 | Kymn et al., [Computing With Residue Numbers in High-Dimensional Representation](https://www.rctn.org/bruno/papers/kymn_residue_NECOreprint.pdf) | 数值超维代数进展；不建议为本题增加剩余数复杂度 |
| 2018，ICML | Bai & Bilmes, [Greed is Still Good](https://proceedings.mlr.press/v80/bai18a.html) | 替代与互补的 BP 分解；近似保证有明确假设 |
| 2024，UAI | Narang et al., [Efficient Interactive Maximization of BP and Weakly Submodular Objectives](https://proceedings.mlr.press/v244/narang24a.html) | 近年组合优化进展；本题固定单好友排序无需在线交互优化 |
| 2025，NeSy | Chen, Lin & Aakur, [CRAFT](https://proceedings.mlr.press/v284/chen25a.html) | 功能可供性与组合推理；原框架是神经符号混合 |
| 2011，SIAM JSC | Oseledets, [Tensor-Train Decomposition](https://epubs.siam.org/doi/10.1137/090752286) | 张量压缩的旧原理；不称 2026 新结构 |
| 2016，NIPS | Stoudenmire & Schwab, [Supervised Learning with Tensor Networks](https://papers.nips.cc/paper_files/paper/2016/file/5314b9674c86e3f9d1ba25ef9bb32895-Paper.pdf) | 张量监督学习；不需要量子硬件 |
| 2025，Scientific Reports | Harvey et al., [Sequence processing with quantum-inspired tensor networks](https://www.nature.com/articles/s41598-024-84295-2) | 最近张量组合结构；不构成推荐量子优势证据 |
| 2024，作者预印本 | You et al., [PHLP](https://arxiv.org/abs/2404.15225) | PH 可不依赖 GNN；链路预测与本题目标不同 |
| 2025-12-31，作者预印本；2026 期刊记录 | Chen et al., [Frequent subgraph-based persistent homology for graph classification](https://arxiv.org/abs/2512.24917) | 近年 filtration 设计；只有大而可信的图才考虑迁移 |
| 2011，Mathematical Programming；2010 在线 | Jiang et al., [Statistical ranking and combinatorial Hodge theory](https://www.web.stanford.edu/~yyye/hodgeRank2011.pdf) | 配对循环审计；标量作差输入时无法产生新发现 |

## 9. 落地建议与验收边界

建议最先写一个小而完整的**玩法需求—好友支持传输**技术原型计划：8–12 个有证据的语义维度，独玩与至少两个好友版本，经典 CUDA 求解，输出运输矩阵、未满足需求、联合推荐排序，以及简单覆盖／余弦／TabM 对照。这里的数字是建议规模，不是实测最优值。

若用户更偏好抽象数学，选择 sheaf 之前先完成一页“节点、局部空间、每个 restriction map、锚点和接口语义”的具体例子；如果写不出，则暂不采用。若想避免手工映射又强调非 NN 代数操作，可优先选择 HDC；若最看重玩法解锁解释，则选择显式组合可供性。

LLM 只在离线一次批次中生成并缓存语义画像、机制结构及独立配对评价；用于构建结构的字段与目标评价需分开。不要让 LLM 按 OT 成本、sheaf 能量或规则公式生成测试真值。所有模型共享同一事前语义信息，GPU 与 seed17 固定；缓存版本、输入来源、求解收敛、结构消融和候选组划分可审计。所有成绩都只支持当前模拟协议内的结论，不能宣传真实因果社交增益。

对于新模型的“新颖性”，最终应说清实际执行了哪种数学操作：**运输、接口投影、符号绑定、集合协同或张量收缩**。这比同时罗列拓扑、量子、超图和大模型更能形成可靠的课程故事。
