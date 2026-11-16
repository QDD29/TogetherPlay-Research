# TogetherPlay：把好友作为游戏的情境属性

此版本独立于 `togetherplay_plan_b_medium_2026-11-15`，复用其数据接入、冻结 LightGCN、API 安全调用与不可变缓存，以及 BatchEnsemble 基础层。旧版保持原样。正式本地训练、预测、优化均要求 CUDA；CPU 仅用于单元冒烟测试与常规数据处理。全程单一随机种子 17，不创建子 agent，不制作演示页面。

## 研究问题与实际技术链

1. **资格与兴趣**：Steam 拥有记录、好友关系、游戏元数据写入 SQLite 关系表。通过带主键索引的 JOIN 筛出本人和好友都拥有、带单人及多人标签代理的游戏，并用集合交集逐项核验。新增官方 Steam 模式类别表，另一次 JOIN 只保留官方可确认两种模式的完整配对组，作为主对照；原始噪声标签候选作为独立对照保留。训练期稀疏交互生成兴趣画像，冻结 LightGCN 提供用户/游戏向量与兴趣排序。
2. **配对情境**：原始候选为 120 名目标用户，每人从高、中、低兴趣排名区间各抽一个游戏；每个用户—游戏组合固定独玩、好友 A、好友 B 三个条件。原始共 360 组、1,080 条情境；官方核验主集的精确规模见 `runs/openai_verified/cohort_summary.json`。好友均来自真实关系并拥有游戏，随机选择不看模拟结果。
3. **稳定模拟画像**：游戏偏好来自历史数据；谨慎程度、分工、难度、社交倾向和协调容忍度是按用户和 seed17 独立生成的假想设定。同一人跨情境不变，不再把谨慎机械绑定到简单难度。没有共同空闲时间、信任值或虚构共同经历。
4. **离线玩家模拟 Agent**：Luna medium 分别扮演玩家，输出接受/拒绝/协商及预期满意度。最多两轮；联合推荐双方的第二轮均观察同一份第一轮快照。双方接受但难度不一致时也启动第二轮。LLM 不输出最终收益、推荐排名或优化方案。结果按请求和情境缓存，只生成一次。
5. **简单规则结算**：独玩接受即参与；联合推荐须双方最终接受且难度一致，才成立。失败不会偷偷转换成另一个独玩方案。个人净值为参与时的预期满意度减 0.35，再减分摊推荐成本；未参与时只扣成本。独玩成本 0.025，联合成本 0.062。总净收益为所有被联系者个人净值之和。常数是透明实验设定，不是真实市场估计。保留原始反馈，后续改成本无需再请求 LLM。
6. **好友属性编辑器 + 双头 TabM**：rank-8 小编辑器结合游戏和双方特征，产生 32 维游戏向量的残差。独玩残差严格为零；好友信息在标准化后也屏蔽。编辑后的游戏与本人特征进入宽度 48、两层、8 成员的共享 BatchEnsemble。两个预测头分别输出总净收益和参与概率（独玩本人参与／联合双人成局）。无额外堆叠 FiLM。此为独立 TabM-style 实现，不冒称官方 TabM 或全新基础算法。
7. **点监督 + 配对差值监督**：训练净收益和成局标签；完整版再训练独玩/A/B 的净收益差与概率差。原始组按目标用户分成 80/20/20 人，训练 720、验证 180、测试 180 条；官方核验后仍保留完整组三个条件及原切分，不按标签好坏筛选。目标用户不作为其他情境的好友，防止反向组合穿透切分；伙伴和游戏允许重叠。这是模拟标签层面的未见目标用户测试，LightGCN 仍可含其训练期历史，不是严格冷启动。
8. **排序与资源分配**：按预期总净收益排序、Top-K；成局概率单独解释，不再乘进已含失败成本的收益。提供 GPU Greedy 和有界精确枚举，在同一人只能参与一次、每个市场接触人数预算为 3 的约束下分配。空推荐收益为零。精确枚举只针对小市场，不宣称通用 GPU MILP。

## 六个公平对照

这六个模型是分别训练的实验对照；运行推荐时只加载其中一个，不把六个模型串联或堆叠部署。

- MLP：单成员表格模型。
- concat_tabm：直接拼接本人、好友和游戏特征。
- ptabm_film：旧 P-TabM 的 FiLM 条件化结构，适配相同双头及新数据；不是拿旧任务 checkpoint 跨任务比成绩。
- friend_editor：游戏属性编辑器 + 双头 + 配对差值监督。
- editor_no_pair：移除配对损失，保留其余结构。
- editor_no_friend：屏蔽好友且关闭编辑，仍知晓独玩/联合条件。

全部固定 seed17，相同切分与优化预算、按验证目标早停；不按测试成绩改超参数。单成员 MLP 因成员数不同参数量不完全一致，报告实际参数量。参与头采用未加权 BCE 保留概率目标，不强行制造拒绝样本。

8 个 BatchEnsemble 成员是预测集成，不把它们硬说成 8 种玩家人格。玩家差异来自每个人固定的条件特征和具体好友，而不是人为给集成分支起人格名字。

## 如何运行

在工作区根目录执行：

```powershell
.\togetherplay_plan_b_social_2026-11-16\Run-SocialB.ps1 -Stage prepare
.\togetherplay_plan_b_social_2026-11-16\Run-SocialB.ps1 -Stage test
.\togetherplay_plan_b_social_2026-11-16\Run-SocialB.ps1 -Stage run -Provider fixture -AllowGenerate
.\togetherplay_plan_b_social_2026-11-16\Run-SocialB.ps1 -Stage generate -Provider openai -AllowGenerate -Limit 18
.\togetherplay_plan_b_social_2026-11-16\Run-SocialB.ps1 -Stage run -Provider openai -AllowGenerate
.\.togetherplay_env\Scripts\python.exe -B .\togetherplay_plan_b_social_2026-11-16\audit_modes.py --all-games
.\togetherplay_plan_b_social_2026-11-16\Run-SocialB.ps1 -Stage qualify -Provider openai
.\togetherplay_plan_b_social_2026-11-16\Run-SocialB.ps1 -Stage train -Provider openai_verified
.\togetherplay_plan_b_social_2026-11-16\Run-SocialB.ps1 -Stage evaluate -Provider openai_verified
.\togetherplay_plan_b_social_2026-11-16\Run-SocialB.ps1 -Stage replay -Provider openai
.\togetherplay_plan_b_social_2026-11-16\Run-SocialB.ps1 -Stage verify
```

Wrapper 复用工作区父目录已有的 DPAPI 加密凭据，不在项目保存明文 key。只有显式 AllowGenerate 允许新请求。OpenAI 正式设置固定 `gpt-6-luna`、`medium`、每批进程 8 个并发请求线程（不是子 agent）、共享最多 5,000 次调用与 1,200 万预算记账 token。正式生成增加了尾部 270 情境的独立批次，总并发上限 16；主批到达已有标签时直接复用。实际消耗按 API usage 记录；网络错误保留不确定的预算预留，需检查后显式恢复。OpenAI API 不提供本实验的随机 seed 参数，不能声称其生成确定；固定缓存保证后续复用完全一致。

训练/评估/回放不需要 API key 或新调用。缓存中包含获批发送的派生实验资料和模拟回答；项目目录不包含凭据。fixture 完全是确定性调试数据，与 OpenAI 标签、模型、报告分别保存，不混做实验结论。

正式训练完成后，可直接对一个测试用户的冻结候选做 GPU 推荐，不接触 LLM：

```powershell
.\.togetherplay_env\Scripts\python.exe -B .\togetherplay_plan_b_social_2026-11-16\recommend.py
.\.togetherplay_env\Scripts\python.exe -B .\togetherplay_plan_b_social_2026-11-16\recommend.py --solo-only
```

可指定 `--user`、`--model`、`--top-k`。这是实验候选上的推理入口，每位目标用户有 3 款游戏的 9 个情境；不冒称已搭建全量在线服务。输出 Top-K 是备选项，最终同时推荐的组合仍需满足分配约束。

## 输出与解释

`data/` 保存资格表、情境、固定画像、来源校验和；`cache/` 保存请求及响应；`runs/` 保存标签、训练契约和 GPU 模型；`reports/` 保存逐情境预测、配对比较、全局分配与报告。

优先阅读 `reports/openai_verified/结论与建议.md`，这是官方模式核验的主对照。`reports/openai/` 是原始标签代理对照。两套六模型均独立训练，复用同一次 LLM 反馈，没有为清洗后的子集再次生成标签。官方类别在首轮标签采集期间补查，筛选规则在查看任何正式模型成绩前确定，并记录在 `audits/analysis_plan.json`。

本轮总览见 `reports/主结果汇总.md`。完整编辑器主测试条件 Top-1 为 67.6%，去配对损失为 55.9%，拼接 TabM 为 73.5%；没有宣称新版全面领先。成局头在 0.5 阈值下的未参与召回仍为 0，其 Brier 与常数先验接近，当前不应作为可靠的成局筛选器。模型与反馈全部保留，便于后续有依据地改进。

必须分清：**双人总净收益与单人净收益之差，不等于本人的好友增益。** 报告另算同一目标用户在匹配条件下的个人净值差。这里是模拟实验对照，不能称真实因果效应。一次 LLM 模拟给出一个接受/拒绝实现；预测概率是学习这一模拟分布的近似，并不是已经测得的真人成局率。游戏元数据仅提供单人/多人标签代理；统一的难度和分工是模拟会话设定，不冒称全部游戏真实支持这些选项。

保留 LLM 是为补充尚无真实反馈的数据层；保留 LightGCN 是为提供大规模历史兴趣；编辑器负责把具体好友变成游戏的动态属性；配对监督使这条立意变成可检验的目标；TabM 承担低成本批量预测。课程中的关系表、关联查询、索引、集合交集、稀疏表示、相似度及排序均有实际代码位置，没有为凑技术强行增加 TF-IDF 或分布式集群。

小批中发现候选元数据噪声：Outlast 等单人游戏也可能带用户赋予的 Multiplayer 标签。因此补查了全部 277 款实验游戏的官方类别，无法获取或无法确认两种模式的游戏不进入主对照。官方类别核验仍不等于逐款确认恰好两人组队、统一难度和分工设置均可用。命令行推荐要求对应模式有官方类别证据，不再把已知标签噪声当合法推荐。

DeepSeek 与 LM Studio 的 provider adapter 及配置入口仍保留；本轮未调用这两者，也不把它们混入 Luna medium 结果。
