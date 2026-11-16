# 独立核验记录：前沿筛选基准与真实图增强

审查日期：2026-11-06。审查人：独立子 agent graph_bigdata；真实图代码另由子 agent real_graph_audit 只读复核。本次仅做源码审查、数据完整性检查和 CPU 微型指标冒烟，没有运行 GPU 训练或正式 GPU 评分。

## 结论与审查版本

没有发现阻塞当前 B 主终点的训练/测试 pair 直接污染。发现并在正式运行前由主控修正了一个 checkpoint 选择口径问题：验证集原包含从未训练的 no-op 行，而部署评分会将 no-op 强制置零；现已只以 active candidate 验证 RMSE 选 epoch。原始反馈 pair=train 断言及增强池数量断言也已加入。

独立数据检查时文件 SHA256：

| 文件 | SHA256 |
|---|---|
| code/benchmark.py | c1430474279d3817a85ab6e5f9eb3345fa3347f4933506db8b1fc49ab65b5d30 |
| code/challengers.py | 4184826f4bbe02a46b6b7cc7c4a892c0cf5e99a4a961262a42088c27b8026e62 |
| protocol.json | 5acc5b171dafc0ffdf963d38cdf2f8606dcf13d7fa00f1dc7226707f75d96c38 |

正式结果应以各次运行保存的 environment/code/protocol hash 为准；后续报告补充不等于追溯修改已冻结的研究假设。上述 hash 对应初次独立审查时版本；随后用户要求所有实验统一单一种子 17，主控正在按此更新实验，旧版本参数不能当作当前单种子协议。

## 已通过的证据

1. 直接读取八个机制 training.npz 的完整反馈子集：每个机制 31,016–31,136 行，所有非负 pair 索引均指向 train 好友边；label 全部有限，weight 全部有限且严格为正。权重来自模拟器参与人数对应的反馈完整概率，训练只使用已实现 label，没有将 expected utility 作为训练目标。
2. 标准输入为 users[4372,50]、games[34088,54]，总维度 169。八机制 original 条件的 train_mask 均恰为 `[132,154]`，分别是训练恒为 1 的多人游戏标记及恒为 0 的 no-op 指示列；没有因浮点均值比较而漏掉的其他常量。被屏蔽均值与交换坐标一致，raw projection 与 challenger 的标准化后屏蔽在当前数据上等价。交换前使用原始数据、交换后再归一化，避免左右角色归一化统计不同导致的伪对称性。
3. 原始好友训练图 34,533 条无向边，没有自环、重复无向边、孤立用户。社交传播只选 `pair_split == train`，没有使用 validation/test 好友边生成特征。
4. coordination 的 B 市场共 71,112 条 pair-action 行，涉及 2,630 个 pair，全部未出现在 original 或 mixed 完整反馈训练 pair 集合中。用户仍是同一批已知用户，不能改称新用户泛化。
5. 主指标聚合已检查 analyze_results.py：用 `sum(expected_sum)/sum(roster users)`；市场大小确有 11/13/16/21/32 等不同值，这个分母处理是必要的。候选 RMSE 以误差平方总和除 active 行总数，再开平方。
6. 按定义，TabM 是各分支分别计算监督损失后平均；预测才取分支均值。注意力和显式交互 challenger 都是独立设计的小模块，不应称为完整复现 HSTU/HLLM 等论文模型。

## 需要保留在结果解读中的限制

| 项目 | 已观察事实 | 正确解读/后续改善 |
|---|---|---|
| A 与历史 A 的不同 | 当前 A 从全部 train 好友分区采样；原 verify_new_run 的 A 要求 pair 曾有已观测训练反馈。coordination 新 A 的 105,188 条 pair-action 中，89,432 条未出现在 original 完整反馈 pair 中；mixed 仍有 79,768 条未观测 | 命名为“train 好友分区 A”。不能叫“已见反馈玩伴 A”，不能直接与历史 A 横向比较。B 主终点不受这项命名差异影响 |
| 图负对照 | 固定 endpoint permutation 保持度数多重集合，未保持每用户度数；原/重标度数相关系数为 0.00075366。与真实 train 边偶然重合 114 条、test 边偶然重合 44 条 | 不是读取 test 图的污染；却同时破坏节点度身份、邻居语义与拓扑对齐。显著差异最多支持“用户对齐的图特征有效”。若要区分结构和度数，应补每用户度保持的边交换与度数单独特征对照 |
| 模型容量 | 基础维度参数量按模块计算：MLP 10,561；PairCross 12,201；TokenAttention 13,801；TabM8 14,080；追加社交维度的 TabM8 为 17,664 | protocol 已明确相同步数但不算力匹配。不能把性能差异全部归因于结构创新。social 与 shuffled_social 维度/容量匹配，较适合图信息贡献的直接对照 |
| mixed 条件 | coordination 原始 31,091 行中非多人个人候选为 0；mixed 同样 31,091 行，包含 1,199 条该类候选，个人 action 总量也从 9,226 变为 10,096 | 同时改变支持域、action比例、pair覆盖与反馈采样。可叫“训练候选覆盖改善”，不能仅归因于一个语义模块；resampled 是有限的重采样对照，不是完全等分布对照 |
| oracle_greedy_gap | 对真值使用同一个 greedy 算法计算参照 | 真值 greedy 不是全局最优上界，差值可以为负。分析器已使用 truth-greedy 命名；不要称最优后悔值或认证最优差距 |
| 方差解释 | 同一世界、同一用户、重叠市场；用户追加约束后实验统一单一种子 17 | 不能给出多种子稳定性结论。市场 bootstrap 不构成独立用户或真实总体置信区间 |
| 不确定性惩罚 | TabM 分支共享参数，std 未做校准；所有预声明 lambda 都报告 | 不能直接称贝叶斯置信度、拒绝风险保证或在线安全保证；不得在 test 挑选最优 lambda |

## 非阻塞工程建议

- `data_provenance.json` 当前只哈希部分 baseline 文件。实际输入还包括 config、train_features.npz、各机制 training.npz，以及 models.py/data.py/allocation.py/common.py；world.games 由这些输入重构，observable_features.npz 并不是实际唯一输入。建议追加不可变补充清单或保存这些实际读取文件的 SHA256。
- `ledger.exists()` 防覆盖判断位于市场缓存生成之后。未来执行前应先拒绝已有运行目录，避免重复启动先覆盖候选缓存和 provenance，再因 ledger 退出。当前单次正式运行不受影响。
- 当前训练损失日志对各 batch 的均值等权平均，末批通常不足 512；这不影响优化/验证，但该日志不是严格全样本加权 MSE。报告训练曲线时宜标注 batch 平均。
- mask 检测用严格相等。当前数据检查通过；泛化为通用模块时应显式定义常量判定和交换闭包，不应随意改成宽容阈值而屏蔽弱信号。

## 真实游玩标签图增强脚本

另交付 `code/real_graph_benchmark.py`：冻结既有 LightGCN 嵌入，以 `e'_u=(1-alpha)e_u+alpha mean_{v in train_friends(u)} e_v` 做只推理消融。按用户最新要求，所有随机性固定为 17，仅使用真实图和一张随机重标图（seed17）；两图各自在 validation split=2 的六个 alpha 值中按 NDCG@20 选择，精确同分取较小 alpha；保存 selection_frozen.json 后，才对 baseline 和两个所选配置分别评分 split=3 一次。共 13 条验证配置记录、3 条测试记录，不宣称多种子稳健性。

候选过滤逐行对齐原 `verify_new_run.verify_backbone`：验证排除已训练正例；测试排除训练及验证正例；仍只在已拥有游戏中排序，保留 split=0 的未玩候选。按分数降序、游戏编号升序确定 tie。GPU 执行社交稀疏传播和稠密矩阵打分，CPU 只做排序、指标和小型冒烟；不重新训练，不读取模拟联合反馈。

独立 real_graph_audit 子 agent 的 250 个随机/重复分数微型样例与原公式比较：Recall 完全相等，NDCG 最大差异 2.22e-16；源数据形状 `[4372,34088]` 与嵌入 `[4372,32]`、`[34088,32]` 匹配。未运行正式 GPU，本记录不宣称已产生真实图实验结果；正式状态以 `results/real_graph/metadata.json` 为准。

这一实验使用真实 Steam 游玩/拥有标签的构造随机留出，不能称为预测未来游玩、验证真实社交因果效应或提升真实共同体验。
