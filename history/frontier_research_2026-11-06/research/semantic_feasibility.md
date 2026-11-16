# 冻结文本表征与冷游戏验证：工程准备记录

记录日期：2026-11-06。主项目继续研究“玩什么、和谁玩”的游戏—玩伴联合推荐。本文的单用户冷游戏检索是辅助机制验证：判断游戏描述是否提供超出粗粒度genres与tags的信息；它不能独立证明共同体验、邀请接受或最终联合分配收益。联合评分器应继续负责双方适配，候选资格、玩家冲突和预算仍由原约束处理。

## 可复用组件与已执行检查

当前 `.togetherplay_env` 有NumPy/SciPy/scikit-learn；已有 `gpu_torch_overlay` 可复用RTX 5070 Ti支持。初查时，本项目及原RecDiff环境没有文本Transformer依赖。`D:/local-qwen-project/.venv/Lib/site-packages` 已有 transformers 5.0.0、tokenizers 0.22.2、huggingface_hub 1.3.4、safetensors 0.7.0，可由当前Python追加到模块搜索路径复用，不必安装sentence-transformers或accelerate。

Qwen原venv的Python启动器指向已不可用的Microsoft Store Python，因此直接启动失败。本脚本始终使用当前工作区Python；追加旧site-packages之前先加载当前torch/numpy，避免更换主运行库。实际BertModel导入发现旧torchvision与当前torch不兼容，出现 `torchvision::nms` 缺失。本脚本在独立文本进程中仅把无关torchvision、torchaudio、librosa标为不可用，保留torch。此隔离不修改任何环境文件，实际BertModel导入已通过。

检索的用户Hugging Face/ModelScope缓存未发现MiniLM/E5；已有Qwen2.5-7B-Instruct不适合本次轻量冻结文本编码。这个结论只覆盖已检查路径，不声称扫描了整台机器。

获主控授权后，已从官方锁定revision下载MiniLM的8个必要文件至 `cache/models/all-MiniLM-L6-v2/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/`。权重 `model.safetensors` 为90,868,376字节，SHA256为 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`；其余文件哈希在同目录 `download_manifest.json`。无需再次下载。

CPU仅执行了结构冒烟和两条文本的加载/分词/前向冒烟。两条相同短文本输出为2×384、有限、单位范数且逐位相同，详见 `results/semantic_coldstart/cpu_text_smoke.json`。权重加载只出现旧版 `embeddings.position_ids` 缓冲区多余，未缺失模型参数；正式脚本对此项显式豁免，其他missing/unexpected/mismatched keys立即报错。本子任务没有启动GPU，没有产出正式检索指标。

## 固定模型与成本

优先模型为 [all-MiniLM-L6-v2官方模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)，Apache-2.0许可，约22.7M参数、384维，适用于短句和短段落，默认截断256 word pieces。锁定revision由[官方API](https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2)核实。权重约90.9MB，当前全目录float32缓存约52.4MB；采用mask-aware mean pooling后L2归一化。

备选 [e5-small-v2官方模型卡](https://huggingface.co/intfloat/e5-small-v2) 为MIT许可、12层、384维、约33.4M参数，官方说明只支持英文。锁定revision为 `ffb93f3bd4047442299a41ebb6fa998a38507c52`，可查[官方提交记录](https://huggingface.co/intfloat/e5-small-v2/commit/ffb93f3bd4047442299a41ebb6fa998a38507c52)。本任务使用项目—项目对称语义特征，因此所有游戏统一加 `query: ` 前缀；不虚构自然语言用户查询。该备选权重尚未下载或执行。

MiniLM在本实验中是廉价可解释的语义信息对照，并非新近提出的大模型。创新叙事应落在语义如何改善双方适配和可执行的联合活动安排，而非宣称MiniLM本身前沿。

## 冻结协议与实际数据覆盖

协议位于 `semantic_protocol.json`，固定seed=17。脚本拒绝其他seed。冷集合只依赖协议ID、seed和source_game_id的SHA256排序，取全部目录前10%；不检查测试效果来挑选冷游戏，也不因覆盖率不足重新采样。固定后保存在 `results/semantic_coldstart/frozen_split.json`，如输入数据、协议或集合变化，脚本会拒绝覆盖。

真实schema来自 `dense_capped2000/interactions.npz` 的shape、indptr、game_index、positive_split，以及 `games.csv.gz` 的game_index、source_game_id、name、tags、description、genres。代码不读取playtime_forever或playtime_2weeks。用户画像只聚合 `positive_split==1` 且不属于冷集合的游戏，均匀求均值后归一化；不读验证/测试游玩值，也不使用原LightGCN表示。

所有方法采用原backbone的相同test-owned候选：已拥有目录减去split=1和split=2已知正例。此排除掩码对所有方法完全一致；它属于评估资格条件，不进入用户画像。冷启动在这里指“冷游戏交互不用于学习画像”，目录内容和拥有资格仍可用；不是时间上首次上架或整个系统毫无历史信息的结论。

| 实际审计项 | 数值 |
|---|---:|
| 用户 / 游戏目录 | 4,372 / 34,088 |
| 拥有关系 | 2,932,131 |
| 冻结冷游戏 | 3,408 |
| 保留的warm训练画像边 | 1,229,600 |
| 画像与cold集合交集 | 0 |
| 无warm画像用户 | 0 |
| 冷测试正例 | 16,466 |
| 有eligible cold positives的用户 | 3,744，覆盖85.64% |
| 无eligible cold positives的用户 | 628 |
| 每名冷任务用户正例中位数 | 3 |
| mixed候选数中位数 / cold-only候选中位数 | 261 / 23 |

主任务 `cold_positive_mixed_catalog`：完整test-owned候选中以split=3且cold的游戏作为目标，必须至少有一个eligible cold positive。`cold_only_catalog`是额外敏感性任务；其候选中位数仅23，因此Recall@20可能自然较高，必须连同Recall@10与候选数解释。`owned_test_all`保留全体测试正例用于观察移除cold训练信息后的整体影响。报告macro Recall/NDCG@10、@20及逐用户结果，不用跨seed稳定性措辞。

## 对照与运行入口

脚本 `code/semantic_coldstart.py` 默认比较genres、tags、tfidf、random、minilm。genres复用原工程6类genre与Casual fallback；tags用多热计数；TF-IDF使用同一name+tags+description文本，4096词上限；标签词表与IDF只在warm目录文本上拟合。random为seed17生成的384维高斯对照。全部方法用相同画像/候选/正例/排名规则；同分按game_index稳定排序。CPU仅负责数据读取、分词和非神经元数据向量化；正式文本前向、画像聚合、余弦评分与排序强制CUDA。

正式命令由主控调度，使用现有GPU overlay：

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = 'E:\大数据技术导论台式\.togetherplay_work\gpu_torch_overlay'
& 'E:\大数据技术导论台式\.togetherplay_env\Scripts\python.exe' 'E:\大数据技术导论台式\frontier_research_2026-11-06\code\semantic_coldstart.py' --seed 17
```

`--prepare-only`只冻结与审计；`--smoke`只运行微型CPU结构检查。默认禁止下载，已下载MiniLM可离线运行。若未来明确加入E5，`--methods e5 --allow-download`只下载固定revision的必要文件并保存哈希，不触发安装。脚本没有任何CPU正式回退。

输出每方法的result.json、逐用户CSV、embedding缓存及协议/源数据/脚本/权重哈希，另记录耗时、显存、软件版本和实际torch模块路径。MiniLM缓存是float32 `[34088,384]` 的npy，行i严格对应game_index=i；`minilm_result.json`给出其绝对路径和SHA256，供后续联合模块读取。

## 接回游戏—玩伴联合推荐

主控后续的joint_semantic实验可将冻结384维向量以seed17固定投影降到32维，追加至游戏特征，沿用双方玩家表征和交换对称的TabM评分器。必须对照同维随机游戏向量，保持联合候选池、市场预算、训练轮数和常量guard一致；评价原市场效用与约束，而不能用单人Recall替代。文本向量还可提供双方兴趣的均值、最小值或差距特征，用于区分共同兴趣与单方偏好；这些仍是待验证设计，不是已确认收益。

当前真实数据的positive_split来自隐式累计行为而非推荐曝光/时间日志，未游玩的拥有游戏并非真实负反馈；冷正例也较稀疏。真实单人冷启动结果只能说明内容信号能否恢复部分个人兴趣。任何“更会选玩伴”“提高一起玩满意度”的主张仍应依赖联合实验，且现阶段联合效用含模拟成分，需如实标记。
