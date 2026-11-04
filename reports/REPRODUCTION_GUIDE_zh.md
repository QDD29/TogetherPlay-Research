# 《一起玩什么》工程复现手册

版本：2026-11-04-cpu-rebuild-v1。报告任务日期：2026-11-04（Asia/Hong_Kong，客户端任务日期）。

## 1. 先明确要执行哪一种复现

“文件完整”“检查点能推理”“指标能独立复算”“一个配置从初始化重训”“整套搜索重新运行”是不同任务。本工程分别提供命令，不能只解压成功就写成训练复现成功。本次报告中的实验、数据及性能结论见 `TECHNICAL_REPORT_zh.md`；交付、跨目录恢复和远端备份状态见独立验收总报告。

原冻结V1已经发现训练覆盖与零方差特征处理缺陷，详见技术报告第6.6节及 `audit/distribution_shift_diagnostic.json`。未带guard前缀的训练和回放入口用于恢复和复算V1，成功回放不表示这一缺陷已修复，也不能把原分支消融作为纯架构收益证据。修复补充研究使用单独的guard入口、检查点和新事件结果，见第11节，不覆盖原结果。

先解压完整工程包，进入包含 `run.py` 的工程根目录。只下载GitHub上的小型源码不足以运行已保存结果回放：还必须有对应数据、映射、检查点、逐市场预测、配置和SHA256清单。

## 2. 环境安装

本次实测使用Python 3.12.14、CPU版PyTorch 2.15.0，完整版本记录在 `requirements.txt` 和 `audit/environment.json`。创建独立Python环境后安装依赖：

```bash
python -m venv .venv
```

先激活刚建立的环境：Linux/macOS用 `source .venv/bin/activate`；Windows PowerShell用 `.venv\Scripts\Activate.ps1`。然后执行：

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

这些是供另一台机器使用的安装步骤；本次托管环境使用已经记录的依赖目录，没有声称在每个操作系统上都安装验证过。

默认入口使用CPU和相对路径，不需要本地CUDA。若想改GPU，需要修改设备管理并重新核验精度、显存和耗时；当前没有GPU性能证据。首次运行建议保留 `configs/cpu_rebuild.json` 中的线程数 4，避免把多进程同时争用CPU的结果当作公平性能比较。

## 3. 使用保存检查点与结果

```bash
python run.py integrity
python run.py test
python run.py verify
python run.py replay
python run.py demo --study v1 --family coordination --regime B --market 0
```

`integrity`按 `manifests/SHA256.json` 检查文件字节；`test`运行当前测试模块；`verify`独立核对协议、底座、负控制、逐市场指标和决策；`replay`从检查点重新计算保存案例的预测和贪心选择，已有基准记录时将新审计写入 `audit/reruns/`；`demo`展示保存结果中的一个预定市场。

演示只打印离线模拟推荐，不联系Steam、不发送好友邀请。输出中的模拟期望净效用不是真实玩家反馈。

当前相关证据：

| 任务 | 实际保存的判定 | 证据 |
| --- | --- | --- |
| 数据来源全量审计 | PASS | audit/data_restore.json |
| 模型功能测试 | PASS | audit/model_functional_tests.json |
| 协议测试 | PASS | audit/protocol_tests.json |
| 独立新运行核验 | PASS | audit/new_run_verification.json |
| 检查点回放 | PASS | audit/new_model_replay.json |
| 冻结配置重训 | PASS | audit/frozen_configuration_refit.json |

表中PASS仅指对应文件记录的范围，不证明候选分布和预处理设计无缺陷。聚合入口、跨目录恢复与完整搜索是否实际执行，以各自审计记录为准，不因命令存在而自动视为完成。

## 4. 数据位置与从附件恢复

完整交付包已包含本次活动数据：`data/dense_capped2000`、游戏目录与映射、训练期统计、可观察特征及合成日志。用户编号和游戏编号必须来自同一版本映射，不能与历史03/04工程的匿名编号混用。

03/04历史工程的38份原源码及依赖文件另保存在 `historical_reference/source/`，另附来源说明，逐文件来源见该目录的 `source_manifest.json`。这些源码不等于历史运行所需的全部大数据与权重；重做历史03/04检查点任务仍需用户对应原附件。原历史密集模拟器及前沿权重的缺失边界也不因恢复这些早期源码而消失。

若从原02号包重做准备，先继续解压其内层 `Steam_Dense_Friends_2026-11-03.zip`，得到 `dense_friends_dataset` 目录，再运行：

```bash
python run.py prepare --source /实际路径/dense_friends_dataset
```

该命令复制同一冻结密集队列并重建训练期特征，不是重新从全部原始Steam用户筛选密集核心。需要全量来源核对时，使用 `scripts/audit_data.py --help` 查看明确的原始和密集数据路径参数，并对照 `reports/ATTACHMENT_DATA_AUDIT_zh.md`。01号原始CSV用于审计；普通检查点回放只需要工程内已冻结的数据子集。

原始密集队列构造源码也已经保存在 `source_data_builder/`，11份原文件及其SHA256来源记录可检查。若要从01号内层原始ZIP重新执行用户筛选、时长聚合、好友图和候选构建，可按该目录README运行：

```bash
python source_data_builder/run.py rebuild --archive /实际路径/Steam_source.zip --dest /实际路径/dense_rebuilt
```

`--archive`必须指向01号包中的内层Steam原始ZIP，不能传01号外层分类包；输入目录结构和归档哈希见 `source_data_builder/README.md`。这一完整原始构造链路本次没有重新运行；本次实际完成的是源码恢复、入口与语法检查、全部所选队列原始记录认证。原构造器依赖单独保留，建议用独立环境，避免覆盖当前训练依赖。

## 5. 在新目录重新训练

避免覆盖已验收的基准目录。目标目录必须不存在：

```bash
python run.py full --dest ../TogetherPlay_fresh_training
```

当前 `full` 的实际顺序是：复制本工程数据和代码到新目录，清空复制目录中的结果、检查点、模拟日志及旧constant_guard审计，再从初始化训练底座、重新生成模拟日志、训练联合模型、评价、独立验证与检查点回放。它不执行原始Steam密集队列重筛选，也不自动重做guard研究、性能基准、PDF报告、远端上传或完整发布打包。

当前 `full` 入口不会把自定义 `--config` 透传给复制目录中的子任务，因此本节完整重跑说明仅针对打包的默认 `configs/cpu_rebuild.json`。自定义配置不属于本文所描述的完整重跑入口范围。第二次 full 完整调参未执行，状态为 NOT VERIFIED。

在自行建立的干净工程目录中，也可使用以下分步入口。该目录须已有源码、配置和冻结数据，但没有旧结果、旧检查点、模拟日志及guard冻结记录；不要把完整交付目录直接当作干净目录执行这些训练命令。

```bash
python run.py backbone
python run.py train
python run.py evaluate
python run.py verify
python run.py replay
```

测试前必须存在全部冻结配置记录。主分析固定为coordination/B；其他机制结果仍全部保存，不用最好的测试场景替换主场景。修改随机种子、成本、特征或模拟器后应建立新版本目录，不能沿用旧检查点和旧成绩。

当前配置中LightGCN每学习率执行 30 次更新，每次采样 65,536 个BPR三元组；这里的一轮不是全量数据epoch。35次联合神经拟合都完整执行 16 轮，没有实际早停；每轮遍历当前完整反馈训练行，之后选逐轮验证RMSE最低的检查点。主机制8类方法各2组预设配置：神经模型配对width/lr，HGB配对叶节点数/学习率。另按确定性规则增加2个已训练宽48检查点的辅助评价标识，不增加拟合；其余7机制仅用主机制冻结配置重训4类方法。

本次已记录的全部联合拟合训练循环计时之和为 1069.11 秒，拟合加逐轮验证计时之和为 1114.55 秒。它们都不是完整任务墙钟时间：还需额外的数据生成、验证策略评价、测试MILP、独立核验和归档。另一台机器的CPU、内存带宽和库版本不同，不能直接承诺相同耗时。

## 6. 只重训一个冻结配置

```bash
python run.py refit
```

命令读取主机制验证选中的 `TabM式 K=8` 配置，使用保存训练日志从初始化重新训练，并在同一验证输入上比较原模型和新模型。首次结果写入 `audit/frozen_configuration_refit.json` 及其比较数组；再次运行写入 `audit/reruns/`，保护发布基准记录。这只证明一个配置的重训范围，不意味着整套配置搜索又执行过一次。

## 7. 因子化性能复算

先确认没有其他训练或性能任务争用CPU，再运行：

```bash
python run.py benchmark --checkpoint checkpoints/coordination/tabm8_trial0.pt --alpha 1.0 --penalty 0.0 --output audit/reruns/performance_v1 --verification-output audit/reruns/performance_v1_verification.json
```

默认测1万、10万、100万候选，批大小1024/8192，普通/冷缓存/热缓存三条路径，各3次，并另测24个真实验证好友市场的完整推荐流程。源候选是已保存验证NPZ，百万规模是整行重采样，context不改写。

脚本保存源文件哈希、抽样索引、独立进程峰值RSS、缓存成本、逐市场决策和误差最坏行。评分阶段与完整推荐流程分别写表，任何数值或决策一致性失败都导致非零退出。冷缓存指投影缓存重新构建，不是操作系统页缓存或首次Python启动。

当前保存的性能证据是 `results/performance/inference_benchmark.json` 和 `audit/factorized_performance_verification.json`；上面的复算命令将新结果写到独立的 `audit/reruns/`，保留正式结果及其哈希。每次复算都应选尚未使用的输出目录，后续重复可加日期或序号。重新计时会受实际机器负载影响；不能只选择最快的一次替换3次记录。

## 8. 在全新目录恢复保存结果

```bash
python run.py restore --dest ../TogetherPlay_restore_check
```

目标目录必须不存在。该入口复制已保存工程，并在新目录运行哈希检查、V1检查点回放和独立验证；检测到已保存guard应用时，还会运行guard-replay与guard-verify。它不训练新模型。审计脚本的重跑输出应进入独立重跑目录，避免修改发布清单所覆盖的基准证据。

“从新目录恢复了已有权重”与“从初始化重新训练出相同模型”分别由restore和refit支持；完整搜索的重新运行需要full的独立运行记录。

## 9. 重新生成报告

结果全部就绪后执行：

```bash
python scripts/build_technical_report.py
python scripts/render_technical_pdf.py
```

报告生成器不训练、不调参、不选择新的测试结果；它读取固定CSV、JSON和源代码说明。必要结果缺失会报错；可选审计记录缺失会标NOT VERIFIED。技术报告的输入文件哈希记录在 `audit/technical_report_sources.json`。

PDF排版入口默认处理技术报告、历史复现报告、前沿验证报告、工程复现手册及验收总报告五份Markdown。其他报告生成器和交付审计需先按各自说明完成；重新排版不会自动补齐缺少的实验或验收证据。

PDF使用工程附带的Noto Sans SC字体和SIL OFL许可证；正式文件应继续经过Poppler渲染和视觉检查。首次PDF创作的宿主技能标记属于本次托管流程，用户在本地运行排版脚本不需要该宿主内部路径。

## 10. 文件定位与常见问题

| 目录/文件 | 用途 |
| --- | --- |
| src/togetherplay/ | 数据、LightGCN、独立模拟器、联合模型、缓存、分配与评价 |
| source_data_builder/ | 原始Steam至密集好友队列构造源码；本次未重新执行完整rebuild |
| historical_reference/source/ | 03/04原源码与README；历史大数据和权重仍依赖对应原附件 |
| configs/cpu_rebuild.json | 固定种子、训练预算、模拟成本、候选规则和主分析声明 |
| data/dense_capped2000/ | 当前真实用户映射、拥有记录、好友边和好友游戏候选 |
| data/simulation/ | 每机制训练和验证情境；参与、缺失反馈及加权训练标签 |
| checkpoints/ | 底座与联合模型；不要只保存导出向量而删除模型结构和权重 |
| results/predictions/ | 逐市场候选、真值、执行结果、模型预测和选中动作 |
| results/all_training_trials.json | 成功与失败试验、参数、每轮日志和验证策略 |
| audit/ | 本次数据、模型、协议、回放、重训和性能核验 |
| reports/ | 技术报告、历史对照、方法适配、复现指南和验收材料 |
| manifests/SHA256.json | 发布文件哈希；修改任何受覆盖文件后须作为新版本重新打包 |

若提示文件不存在，先检查是否只拿到了源码包；若出现映射越界，检查是否混入03/04历史队列；若预测可以回放而训练不一致，先比较依赖版本、线程数、种子和保存配置。不要删除失败记录后宣布通过。

主研究不要求xgboost，`requirements.txt`中的xgboost仅用于可选历史04检查点回放。报告中没有安装或测试过的GPU、分布式框架及在线系统，不属于当前已验收的功能。

## 11. 单独恢复与复算guard补充研究

先核验保存的修复检查点和新事件结果：

```bash
python run.py guard-replay
python run.py guard-verify
python run.py demo --study guard --family coordination --regime B --market 0
```

这些入口处理 `checkpoints/constant_guard/` 和 `results/constant_guard/`，不替换V1。公开入口自行设置工程模块路径，用户不需要手动配置PYTHONPATH。`demo`默认仍为v1，因此查看修复研究时必须显式写 `--study guard`。

如要从一套重新生成的V1开始重做这一干预，应在新的工作目录先完成第5节的完整V1流程，再按顺序运行：

```bash
python run.py guard-prepare
python run.py guard-apply
python run.py guard-evaluate
python run.py guard-replay
python run.py guard-verify
```

`guard-prepare`冻结来源哈希、严格常数列规则、模型与策略以及新事件随机流；`guard-apply`复制模型并将首层对应列归零，检查全部训练及逐行验证前向；`guard-evaluate`按冻结种子生成新事件并评价；其余两条用于回放与独立核验。准备和应用入口拒绝覆盖已有研究，不能在已验收目录反复运行后挑选结果。它们都不是联合模型重训，原V1选定的策略也没有因guard重新调优。

guard检查点的独立性能入口为：

```bash
python run.py benchmark --checkpoint checkpoints/constant_guard/coordination/tabm8.pt --alpha 1.0 --penalty 0.0 --output audit/reruns/performance_guard --verification-output audit/reruns/performance_guard_verification.json
```

它与V1基准采用相同规模、批大小、3次重复和24市场，新复算写入 `audit/reruns/`，不会覆盖 `results/constant_guard_performance/` 的正式实测记录。示例目录应当尚未存在，后续复算另加未使用的后缀；两套性能必须分别读取，不能拿旧权重的计时当作新权重实测。重新测量前确认没有训练、市场评价或独立验证同时争用CPU。原实际执行命令保存在 `audit/constant_guard_performance_execution.json`，它是已运行证据，不应在原交付目录照抄覆盖。

修复研究属于发现V1缺陷后的工程补充；训练期严格常数屏蔽不等于补齐个人游戏的训练分布。新事件继续使用相同用户、底座和模拟世界，效果范围以技术报告第14节及对应审计为准。
