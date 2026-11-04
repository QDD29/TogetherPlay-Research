# Steam 冷启动：协同底座全量对照

本项目比较 MF、LightGCN、XSimGCL 与 LightGCN+DimCL 在同一个整游戏冷启动流程中的表现。先看 `REPORT_zh.md`（最终结果），再看 `protocol.json` 和 `provenance/SOURCES_AND_ADAPTATIONS.md`。

## 数据和模型

所有行为来自已提供的 Steam 实验包；同一批10,000用户、4,069暖游戏、871验证冷游戏、873测试冷游戏。只用616,824条暖训练边，另留出暖验证与暖测试；原来的冷游戏划分保持不变。

每个候选底座输出64维用户/物品向量，每个选中底座重新训练3种DMCIR式生成器（直接内容、同参照信息直接生成、参照残差）。每个底座使用17、29、43三个端到端种子，不再共享同一位协同老师。所有实现均为明确记录的CPU适配，不是原论文榜单的完整复现。

## 环境

Python3.13、PyTorch2.10+CPU，numpy、scipy、pandas、scikit-learn、psutil。精确版本见 `provenance/environment.json`；`requirements.txt`锁定本次版本，PyTorch的CPU构建信息另见环境记录。训练每个worker用2个线程，最多2个worker并行。没有GPU实测。建议在独立虚拟环境安装依赖。

```bash
pip install -r requirements.txt
```

## 快速确定性回放

在解压后的目录中运行：

```bash
python src/portable_replay.py
```

它加载测试之前由验证选择的残差流程底座seed17，重新生成873个冷游戏向量，为9,063用户排序，并与保存结果逐项核对。不会重训或重选参数。

## 重算全部评价

已有检查点和输入均包含在包中：

```bash
python src/evaluate_study.py
python src/evaluate_mixed.py
python src/analyze_study.py
python src/verify_study.py
```

评价脚本会先检查4类模型全部训练结束，并记录所有检查点哈希。暖/冷测试结果都不参与参数选择。混合目录是次要诊断，不改变主任务选择。

## 从头重训，保留归档结果

```bash
python src/create_clean_run.py --dest ../steam_backbone_clean_run
cd ../steam_backbone_clean_run
python src/run_scheduler.py
python src/evaluate_study.py
python src/evaluate_mixed.py
python src/analyze_study.py
python src/verify_study.py
for model in mf lightgcn xsimgcl dimcl; do
  python src/benchmark_costs.py --kind "$model"
done
```

新目录必须不存在；工具不会删除或改写原结果。调参采用最终保留的验证搜索空间（MF/LightGCN各2个候选，XSimGCL/DimCL各4个候选），3个种子。训练规模与时间取决于CPU；每个阶段使用实测RSS记录，不承诺其他机器耗时。

## 对照和范围

- 只看新游戏的主测试：从全部873款冷游戏选Top20，无抽样负例，不按拥有集合过滤。
- 老游戏测试：在全部4,069暖游戏中排名，屏蔽暖训练记录。
- 混合诊断：4,069暖游戏＋873冷游戏共同排序；目标是暖测试正例与冷测试正例，另外单独报告冷游戏召回。没有再调暖冷分数校准。
- 原始TF-IDF和128维SVD内容基线都只用相同616,824条训练边构造用户画像。
- 未观测不等于明确不喜欢；结果是静态正例恢复，不是线上满意度或真实发售时点验证。
- 社区标签/简介为回顾性快照，受众筛选采用原观测至少50名用户；结论不能外推到全部零观测真实首发游戏。
- 原物品划分已经被前轮研究查看，本轮是后续比较；用户bootstrap不覆盖物品划分的不确定性。
- 大批量训练、CL最多512个不同节点等CPU适配，以及追加低CL权重验证搜索均有明示；不能把本轮预算内结果称为各模型充分调优的能力上限。

## 关键文件

- `results/primary_cold_results.csv`：固定残差扩散下各底座的冷启动结果。
- `results/summary.csv`：全部方法、划分的均值、标准差、最小和最大值。
- `results/all_metrics.csv`：每次独立运行的完整成绩。
- `results/warm_results.csv`：老游戏测试结果。
- `results/mixed_summary.csv`：暖冷混合候选诊断。
- `results/paired_contrasts.csv`：逐种子差值与固定模型条件下的用户区间。
- `results/training_resources.csv`：每次训练的耗时、RSS峰值与参数量。
- `results/isolated_cost_*.json`：单worker的公平成本测量。
- `results/training_budget_diagnostic.csv`：是否在预算边界取得最佳验证成绩。
- `results/independent_verification.json`：独立计算、合法性、冻结哈希核验。
- `results/original_source_audit.json`：与最初原始ZIP的逐列对照。
- `results/teachers/` 和 `results/transfers/`：模型、向量、日志和验证选择。
- `results/evaluation/`：逐用户排名与指标、生成向量。

包中不含字体文件。图中字体只在绘图环境读取，不分发字体。
