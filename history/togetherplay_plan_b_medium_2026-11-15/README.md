# TogetherPlay：Luna medium 扩大实验

日期：2026-11-15。用户已明确授权向 OpenAI 发送所说明的游戏资料、Steam 行为衍生偏好、假设玩家画像、推荐情境及训练反馈，并要求 medium 推理和扩大测试。

**正式实验已完成。** 三种选样、15个最终模型、共33次GPU拟合；seed17，57项测试通过。优先阅读 [结论与建议](E:/大数据技术导论台式/togetherplay_plan_b_medium_2026-11-15/reports/结论与建议.md)。报告同时保留正面发现与失败结果：主动选样的优势取决于标签预算，P-TabM未稳定优于拼接TabM，行为头尚未充分区分不同决策。

## 固定实验协议

- 保留 LightGCN → 主动实验 → 混合模拟与确定性结算 → P-TabM → 约束推荐主线。好友仍是游戏对当前玩家的一项社交属性。
- 所有本地随机过程 seed17；拟合、模型推断、主动评分、约束决策使用 CUDA。API 不支持的 seed 不伪造；远端随机性通过保存首次有效响应、后续缓存重放管理。
- Luna 使用 `reasoning.effort=medium`，每次最多4096输出token。不同情境最多4个并发；每一情境内部严格保留两轮决策顺序。
- 预算为共享缓存最多2500次调用、600万token；包含规划、修复及重新生成。没有无限重试。传输故障冻结；已返回的 incomplete 输出最多重新生成两次，保留所有尝试与费用。拒绝/过滤不重试，无效结果不变成玩家拒绝标签。
- 共192情境：128候选训练、32固定验证、32固定测试；分割单位为真实好友对。用户、游戏可跨集合重合。
- 每种选样策略初始8块，再3轮各8块，每块同一好友对在两款游戏上的对照。最终64训练情境（384动作标签）、32验证情境（192条）、32测试情境（192条），共768条。
- 比较 `active_agent`、`active_score`、`random`，各训练P-TabM、拼接TabM、MLP、去行为损失、去玩家条件五种模型。共享教师缓存，验证/测试标签相同；相同块预算不代表相同API成本。
- 这是扩大后的受控课程项目实验，仍只有40名候选用户、12款游戏的原有子集；不称为互联网级大规模或真实玩家效果验证。

## 运行

在本目录 PowerShell 中：

```powershell
.\Run-ActiveB.ps1 -Stage doctor -Provider openai
.\Run-ActiveB.ps1 -Stage run -Provider openai -Strategy active_agent -AllowGenerate
.\Run-ActiveB.ps1 -Stage run -Provider openai -Strategy active_score -AllowGenerate
.\Run-ActiveB.ps1 -Stage run -Provider openai -Strategy random -AllowGenerate
```

按顺序运行策略，避免同时争用同一缓存键。密钥从已授权的本机 Windows 加密文件自动读取，不出现在命令、日志或交付包。`monitor.py`只查看本地进度，不联网。生成完成后，训练、评估、replay无需重新调用LLM。

原工程与low档试跑在相邻目录保留。low档累计20次请求、37707token；第20次响应不完整，未完成正式训练。medium独立数据池、缓存、提示版本和模型检查点，不混合low标签。工程细节参见 `docs/PREVIOUS_VERSION_README.md`，其中旧数据规模和low配置仅作历史记录。

随机对照发生过网络传输失败，逐条检查后用显式 `-Stage recover -RecoverCall <失败调用哈希> -AllowGenerate` 补发相应请求；确切次数以最终报告为准。失败记录及不确定token预留不删除；成功替代响应通过单独的recovery映射关联，恢复时其他完成标签全部复用。该操作不是自动网络重试。未知原请求消耗与成功响应usage分开报告。新增恢复路径通过独立测试，总计57项检查通过。

## 状态与解释

以 `runs/openai_*/results/summary.json`、`dataset/frozen_manifest.json`、`audits/replay.json` 为完成证据。尚未出现的结果不能视为完成。条件化诊断只证明结构响应，不证明真实心理模拟；教师类别多样不等于真人校准；合成环境收益不等于真实社交因果效应。
