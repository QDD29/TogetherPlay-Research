# 一起玩什么：密集真实好友上的单种子实验工程

**主入口：`REPORT_zh.pdf` 与 `REPORT_zh.md`。** 本轮保持游戏、玩伴和动作联合选择的原目标。使用4,372人的真实好友密集子图，固定种子17；允许单种子探索性正结果，不以多种子稳定为验收条件。

真实：好友关系、游戏拥有记录、训练正时长关系及游戏内容。
合成：角色、技能、节奏、信任测量、活动条件、接受、参与和共同体验。
**任何效用、共同活动和满意度数字都不是Steam真实玩家效果。**

## 目录与证据

- `input/`：从用户上传密集数据包提取的实际所需输入，保留源许可、映射与哈希清单。未改写原始值。
- `data/`：训练期内容、图输入和新训练LightGCN表示。
- `configs/`：执行协议、8种模拟机制、底座选择。开发阶段修订在`audit/`中留痕。
- `src/`：预处理、模拟、模型、搜索、候选补齐、测试、消融、独立验证、报告与演示。
- `results/<机制>/`：观察日志、Optuna SQLite及CSV、开发与最终验证、A/B全部候选/预测/选择、补充实验和逐市场记录。
- `results/analysis/`：完整比较表、配对差值、条件bootstrap区间与执行计数。
- `checkpoints/`：每类模型两个全量训练候选、验证选出的正式模型、个人基线、补充重训和保留的开发阶段模型。
- `audit/`：输入来源核验、开发修订、最终冻结哈希、资源记录、独立复算、重新训练及新目录回放证据。
- `docs/METHODS_zh.md`：完整任务定义与限制。
- `docs/PARAMETERS_zh.md`：可调参数、实际搜索范围及重跑说明。

所有文件均可离线读取，实验脚本不调用收费API、不连接Steam账户、不实际发送好友邀请。模型序列化为本项目自行训练的可信joblib/PyTorch对象；不要加载来源不明的替换文件。

## 安装

实测环境是Linux、Python3.13.5、4核CPU配额、4 GiB内存，无GPU。`requirements.txt`锁定本轮版本；CPU版PyTorch可能需要官方CPU wheel源。未宣称用户Windows或GPU环境已经测试。

```bash
python -m venv .venv
# Linux / WSL
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 核验与演示

```bash
python run.py integrity
python run.py replay
python run.py verify
python run.py probability-check
python run.py demo --family complement --regime B --market 0
```

`integrity`对照发布哈希。`replay`用公开输入重新推理并核对保存的决定；不需要模拟器隐藏人格。`verify`从逐候选真值和选择独立复算指标与约束，再做权重回放。`probability-check`检验模拟概率公式与随机执行的一致性，不检验现实逼真程度。

演示输出匿名用户、游戏、推荐动作、预测收益和模拟执行状态。状态0/1/2/3/4依次为无人、仅u、仅v、双方分别玩、双方一起玩；它们不能显示为真实好友确认。

## 固定配置从头训练

```bash
python run.py refit-selected --family complement --dest ../frozen_refit
```

此命令重新生成同一训练日志，从初始化训练该机制已冻结的配置，并对照验证预测。目标目录必须不存在。它不重新选参。

## 从规范化真实输入完整重跑

```bash
python run.py full --dest ../new_dense_study
```

目标必须是新目录。命令依次执行底座、搜索、补齐个人候选后的最终复筛、A/B测试、预定补充实验、分析和验证。当前交付包含完整执行结果，但未再次完整重搜所有1,344个试验；已实际执行的恢复验证是保存权重回放，另有一个冻结配置从初始化重训。

完整重搜可能因搜索恢复顺序、库版本及浮点差异产生不同的TPE轨迹。应对照任务和评估口径，而不是在不同环境下承诺字节级模型相同。默认调度限制并行工作数，避免把CPU内存误当GPU显存。

## 重要比较边界

主训练仅使用`pair_split=train`的共同活动日志；A为这些好友对的新情境，可能重见好友—游戏组合；B为留出好友对的共同反馈测试，好友关系作为候选资格已知。均不是未来时间预测，也不是新用户冷启动。

初期搜索中个人候选较少，最终测试前为每个可单独玩的共同候选补齐双方同游戏个人备选，再用新的验证情境从所有保留的前两名模型中重新选择。早期搜索及复筛保留在`audit/pre_candidate_completion/`，不能混作最终测试。

所有最终策略使用相同的候选和预算；不参加者无活动体验。无共同活动时条件体验指标为空，不填零。净效用差、共同活动数和条件体验是不同指标。

预测数组中的逐字节重复向量按`A/B_prediction_aliases.json`去重。读取任意策略预测：

```python
import json
import numpy as np
from pathlib import Path
p = Path('results/complement')
aliases = json.loads((p/'B_prediction_aliases.json').read_text())
arrays = np.load(p/'B_predictions.npz', allow_pickle=False)
selected_system_scores = arrays[aliases['selected_system']]
```

重新执行核验会更新相应审计日志的时间字段，因此随后发布哈希可能与初始包不同；初次应先执行`integrity`。不要覆盖已有实验来追逐更好的测试成绩。
