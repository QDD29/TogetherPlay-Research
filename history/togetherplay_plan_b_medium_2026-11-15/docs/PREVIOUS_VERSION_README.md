# 一起玩什么：方案 B 主动实验与 P-TabM

2026-11-15。保留方案 B 的混合仿真、收益代理与约束决策，增加主动实验控制器和玩家条件化行为学习。主线仍是：好友作为游戏对当前用户的一项社交属性。

## 已完成与尚未发生

- 已实现真实资格候选、按好友对隔离的数据池、两轮主动实验、玩家行为模拟协议、五状态结算、P-TabM、对照/消融、Greedy 与原二元 MILP 问题的精确求解、缓存与预算审计。
- 已复用本机 RTX 5070 Ti、现有 Python 环境与 CUDA PyTorch overlay 跑通完整 GPU 链路。全部实验 seed17。
- 当前运行结果的教师是**确定性的非 LLM 测试替身（fixture）**；主动规划器也是明确的非 LLM 测试分支。这些只验证软件链路，不证明教师质量、主动学习优势或真实玩家模拟效果。
- OpenAI `gpt-6-luna` Responses 接口及结构化请求已通过本地 HTTP mock 测试；**尚未连接真实 OpenAI 服务、尚未产生 OpenAI 调用或费用**。用户随后在本机接入密钥，再生成独立正式教师数据。
- 原工程只读，1,331个原文件的完整哈希清单在 `audits/original_readonly_manifest.json`，原交付 ZIP 已存在并记录哈希。
- 无演示网页，无移动端。

## 最短运行方式

在本目录打开 PowerShell：

```powershell
.\Run-ActiveB.ps1 -Stage doctor
.\Run-ActiveB.ps1 -Stage verify
.\Run-ActiveB.ps1 -Stage replay -Provider fixture -Strategy active_agent
```

`doctor`只检查本地环境和密钥是否存在，不请求网络，也不显示密钥。现有工作区的 `.togetherplay_env`、`.togetherplay_work/gpu_torch_overlay`、`.togetherplay_work/baseline` 为运行依赖，未重复安装或打包大型数据/权重。

## 接入用户批准的 OpenAI GPT-6 Luna

若希望由 Codex 接着运行实验，在 PowerShell 中执行 ` .\Connect-OpenAI.ps1 -ForAgent`，隐藏输入密钥后回复“已接入”。此选项使用 Windows DPAPI 将密钥加密保存在工作区的 `.togetherplay_secrets/openai.dpapi.xml`，供同机同一 Windows 用户的后续实验进程解密。该目录在本工程外，不进入工程交付包，并有独立 Git 忽略规则。`Run-ActiveB.ps1 -Provider openai` 自动读取后仅向子进程传递环境变量，运行结束后清除它加载的变量。接入脚本只运行本地 doctor，不访问 API。若换 Windows 用户或电脑需重新接入；删除该加密文件即可移除本地保存。以下无 `-ForAgent` 的方式仅用于你自己在同一终端运行。

在同一个 PowerShell 窗口执行：

```powershell
.\Connect-OpenAI.ps1
.\Run-ActiveB.ps1 -Stage run -Provider openai -Strategy active_agent -AllowGenerate
```

第一条命令在本机隐藏输入 API key，只保存在当前 PowerShell 进程的 `OPENAI_API_KEY` 环境变量，不写入配置、命令历史、日志或缓存。不需要在聊天里粘贴密钥。第一条命令本身不发送 API 请求。

第二条命令才允许发送请求。依次执行：初始小批教师质量检查 → 固定验证/测试集生成 → 两轮主动选择与临时 GPU 拟合 → 冻结数据 → 五种学生训练 → GPU 评分与约束决策。所有云端结果进入 `runs/openai_active_agent` 和 `cache/openai`，与fixture完全分开。

配置为 `configs/openai.json`：模型 `gpt-6-luna`、reasoning effort `low`、Responses API、严格 JSON Schema、`store:false`。不发送该推理配置不支持的 temperature/top_p，也不虚构 API seed 支持。模型标识由官方文档核实；账号权限、网络及真实响应质量仍待首次连接验证。[模型文档](https://developers.openai.com/api/docs/models/gpt-6-luna)、[结构化输出文档](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses)。

默认整个缓存命名空间最多1200次请求、300万输入输出token；规划器、玩家、JSON修复都计入。每次请求最多2048输出token，按32768输入token的保守本地上界预留预算（此上界不是实际消耗，也不发送给API）。成功后按服务端usage结算；限额无法覆盖下一次请求时停止。未发生的重放不重新收费。这里是token/调用数限制，不是美元价格保证。

缺少密钥时，在任何网络请求或预算预留之前停止。远端报错/中断后不静默重试，防止重复调用；HTTP状态保留，响应体和授权头不记录。先检查失败与预算，再决定是否以 `-ExperimentId v2` 建立独立版本重试；不要删除旧缓存来假装从未调用。

若只想生成数据、不立即进行最终对照训练：

```powershell
.\Run-ActiveB.ps1 -Stage generate -Provider openai -Strategy active_agent -AllowGenerate
.\Run-ActiveB.ps1 -Stage train -Provider openai -Strategy active_agent
.\Run-ActiveB.ps1 -Stage evaluate -Provider openai -Strategy active_agent
.\Run-ActiveB.ps1 -Stage replay -Provider openai -Strategy active_agent
```

`generate`包含主动选样需要的临时模型拟合；它不是单次HTTP请求。`train/evaluate/replay`禁止打开生成开关。后续重复实验不需要每轮调用LLM。

## 技术框架与模块职责

真实Steam好友/拥有关系 → 冻结LightGCN兴趣 → 未标注情境池 → 主动实验Agent → 玩家行为 → 确定性环境结算 → P-TabM → Greedy/约束最优推荐。

### 数据与实验

当前候选池112情境：训练池96、固定验证8、固定测试8。每个块为同一真实好友对在两款共同拥有游戏上的对照；块内Persona固定，个体游戏兴趣随游戏变化。真实好友对在三种划分间隔离；用户和游戏可重合，因此不声称新用户或新游戏测试。

每个策略从训练池初始选4块，再2轮各选4块，总共12块/24个训练情境。每个情境模拟6种合法动作，得到训练144、验证48、测试48条动作标签，共240条。测试只有4个独立好友对，用于当前小规模链路验证，不代表大规模质量结论。

玩家画像使用真实训练期兴趣与明确标注的假设Persona。已删除共同空闲、时段、疲劳、信任、随机关系记忆和随机角色互补要求。原五状态、动作成本与合成体验公式保留，跨游戏独立作用仍可能受到固定合作奖励影响；不把这些标签当真实社交因果效果。

### 主动实验

`active_agent`：GPU计算学生成员差异、与MLP的分歧、首选动作间距及覆盖度 → 向规划LLM提供训练池短名单和训练反馈 → 选择不同的完整对照块 → 模拟其全部合法动作 → 更新临时学生。

每批保留一个seed17随机探索块，避免只挑难例。玩家模拟器看不到选样分数、实验意图、学生预测或测试结果。规划器只选择候选ID，不修改Persona、不制造标签、不决定环境收益。内部成员分歧是启发式，不是校准置信区间。

`random`提供同数量块的随机对照；`active_score`提供无需规划LLM的分数选样对照。相同块数不等于相同token/调用成本；分别报告历史逻辑成本与当前进程新调用数。

```powershell
.\Run-ActiveB.ps1 -Stage run -Provider openai -Strategy random -AllowGenerate
```

同一教师/协议下，相同情境会复用缓存；三种策略共享同一版本的持久预算。选择记录位于 `runs/<provider>_<strategy>/acquisition/round_*/selection.json`。

### 玩家教师与环境

共享模型分别扮演u/v，最多两轮，仅协商难度与角色。关联推荐首轮同时曝光，避免人为顺序影响；邀请接收者只在邀请方没有拒绝后接触信息。共同动作提供对方的公开情境画像，个人/独立推荐不提供对方画像。

教师给出行为、主观偏好及证据ID，环境核验资格并结算唯一五状态和收益。无效响应不会变成拒绝或负收益标签。首次响应与最终响应分别保存；没有接触到推荐的人使用行为mask，不当成拒绝。

初始批次若响应只有一个类别，质量门会停止继续扩量，不会强迫生成拒绝比例。通过质量门只说明出现了差异，不等于差异符合真人。

### P-TabM

独立实现的TabM-style BatchEnsemble适配，不冒充官方TabM复现。主干参数共享，FiLM模块由双方画像生成逐层缩放/平移；共享行为头分别预测u/v首次回应，收益头预测原净收益。

当前P-TabM约33,299参数，不含冻结LightGCN与教师权重。8个内部集成成员不是8个人；不同人由画像条件输入。个人/独立推荐的行为路径结构性屏蔽对方画像；平台收益路径保留双方信息。邀请接收者的预测是事前边际首回应代理，并未输入未来实际邀请方回应。

五种对照：P-TabM、拼接TabM、MLP、P-TabM无行为辅助损失、P-TabM无全部玩家条件。后者移除全部Z，包括画像与用户嵌入，不仅是合成人格；无行为版本的行为头未训练，不报告其行为准确率。

模型仅输入事前白名单数值特征。教师看游戏文本，学生使用类型/标签摘要和LightGCN向量，因此是有信息压缩的代理，不承诺无损模拟教师。损失为逐成员收益MSE＋曝光掩码行为CE，按验证收益误差早停。

### 决策层与GPU边界

保留同一用户不能同时加入两个推荐活动、每情境最多一个动作、曝光预算等原二元MILP约束。为遵守正式运行使用GPU，本版本在小市场上使用**CUDA有界精确枚举**求解该二元问题，Greedy也用CUDA评分与可行性计算。

这不是通用GPU MILP求解器。默认每市场4情境，每情境不超过6选择；超过200万组合显式停止，不静默切换CPU。求解空间为当前声明候选，不是所有Steam组合。每个结果均通过独立可行性检查。

## 结果、核验与恢复

- `runs/fixture_active_agent/results/summary.json`：主动流程的测试替身结果。
- `runs/fixture_random/results/summary.json`：随机对照的测试替身结果。
- `runs/*/dataset/frozen_manifest.json`：数据哈希、选中块及来源。
- `runs/*/models/*/provenance.json`：CUDA、seed、参数、训练数据哈希与最佳轮数。
- `runs/*/audits/replay.json`：全部动作重新结算并确认新增调用0。
- `runs/*/audits/logical_generation_cost.json`：本数据引用的历史玩家/规划请求成本；fixture token为估算。
- `audits/final_verification.json`：最终工程核验。

```powershell
.\Run-ActiveB.ps1 -Stage test
.\Run-ActiveB.ps1 -Stage verify
```

普通中断后重跑同一命令会复用缓存、选择记录与已完成模型。训练阶段有事前契约和完成标记；半完成训练按相同契约重做，完整checkpoint校验后加载。若数据、模型代码或提示发生变化，不能覆盖冻结版本；使用独立实验ID，必要时创建新数据版本目录。

DeepSeek与LM Studio适配器保留，配置见 `configs/*.example.json`；本轮只做接口mock，无真实连接测试。不要把它们的模型名或行为表现当作已核实的运行结果。
