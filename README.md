# 一起玩什么：CPU重建实验工程

本工程基于真实Steam好友和拥有记录，联合选择玩家、玩伴、游戏及推荐动作。
邀请响应、共同参与和体验来自显式模拟器；它们不是Steam真实反馈。

这是2026-11-04新实现与新运行，原前沿工程没有找回，不能视为原2.87%结论的恢复。
历史原件和本次结果分目录保存。最终验收结论见 `reports/ACCEPTANCE_REPORT_zh.md`。

**已知缺陷与修复范围：**原V1训练只覆盖多人共有游戏，常数标记的标准化导致部分非多人个人候选异常外推。
V1权重、结果和失败证据完整保留；`checkpoints/constant_guard/`是仅依据训练常数列进行确定性屏蔽的修复检查点。
`results/constant_guard/`是一次明确标注的事后新活动验证，沿用原模型与策略，不是重新训练或独立世界盲测。
回放PASS表示记录可恢复，不代表原V1缺陷不存在。当前研究演示优先检查修复结果，并同时保留原实验对照。

## 环境

已实测CPU和Python 3.12。先创建虚拟环境，再安装CPU PyTorch及其余依赖：

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

项目未实测GPU性能或8GB显存占用。XGBoost仅用于可选历史原型回放；新联合实验使用HGB。

## 使用交付中的数据和权重

完整ZIP可直接解压使用。若使用三个分包，请全部解压到**同一个父目录**；
每个包自带相同的顶层 `TogetherPlay-Research/`，文件会合并。
若已从GitHub克隆本项目，应把分包解压到克隆目录的父目录，避免重复嵌套。
随后进入 `TogetherPlay-Research`，运行：

```bash
python run.py integrity
python run.py test
python run.py verify
python run.py replay
python run.py guard-replay
python run.py guard-verify
python run.py demo --study guard --family coordination --regime B --market 0
python run.py restore --dest ../TogetherPlay-restored
```

`restore`复制到全新目录，校验清单、重放模型并独立复算结果；它不重做训练。
`verify`复算逐候选/逐市场结果和约束；`replay`从检查点重新预测并检查动作。
`guard-replay`从原检查点重新构建训练常数列投影并核对修复权重；`guard-verify`独立检查补充结果。
`demo --study guard`展示修复研究的保存市场；`--study v1`展示保留的原实验。
修复研究的预测和选择保存在 `results/constant_guard/predictions/`。

## 从初始化重新训练

完整重跑应使用下方 `full --dest` 建立新的研究目录。以下分步骤命令用于新研究副本，
会写入训练结果，不应在保留正式交付证据的原目录执行。只验证一个已冻结配置时直接用 `refit`，
它会把后续重跑结果写到 `audit/reruns/`。

```bash
python run.py backbone
python run.py train
python run.py evaluate
python run.py verify
python run.py refit
```

LightGCN训练图仅包含positive_split=1；本次每个抽样轮次做一次65536三元组的BPR更新，
30次更新不等于30次完整遍历训练边。三种学习率只用验证集选择。

联合训练在时间协调场景对八类配置分别比较两个预设超参数组合，并以验证集选定参数；
其余七种机制使用这些冻结参数重训四个模型。Optuna记录试验状态，不将两个预设组合称为TPE搜索。
最终测试在全部模型和策略冻结后生成；不得根据测试结果改动主分析场景。

```bash
# 只对一个已经冻结的TabM配置从初始化重训并比较验证预测
python run.py refit
# 新目录重跑全部训练和测试（与恢复权重是两种不同操作）
python run.py full --dest ../TogetherPlay-full-retrain
```

`full`说明针对打包的 `configs/cpu_rebuild.json`。当前入口不向子流程透传自定义 `--config`，
因此不要用 `full --config custom.json` 期待自定义的全流水线。本次也没有执行第二遍完整搜索。

需要在全新研究目录重新构建同一确定性guard补充时，在主流程完成后执行：

```bash
python run.py guard-prepare
python run.py guard-apply
python run.py guard-evaluate
python run.py guard-verify
```

这些命令拒绝覆盖已存在的正式研究；交付原目录请使用只读回放/核验命令。
恒定列依据训练样本及其玩家交换识别；训练和逐行预测验证输出不变，不代表策略验证市场的决策不变。
修复未重新选参数或策略，也未补齐非多人个人游戏的训练反馈。

如果仅持有原始02号包，先解开其中Steam_Dense_Friends_2026-11-03.zip，再运行：

```bash
python run.py prepare --source /path/to/dense_friends_dataset
```

## 文件与边界

- `src/togetherplay`：数据、LightGCN、独立模拟器、评分器、因子化和分配实现。
- `data/dense_capped2000`：真实映射、拥有关系、好友及合法游戏交集。
- `data/simulation`：本次合成训练日志及独立验证输入。
- `checkpoints`：本次所有正式拟合检查点与超参数。
- `results/predictions`：共同候选、每模型预测、选中动作和模拟结果。
- `audit`：本次独立核验、模型选择冻结、回放、重训及恢复记录。
- `historical_reference`：仅供对照的原报告、汇总与38份历史源码及依赖文件快照，不是新模型效果证明；严格重跑03/04历史检查点仍需用户原始附件中的数据与权重。
- `reports`：完整中文方法、对照、前沿验证和验收报告。

个人候选覆盖每个可单独游玩的共同候选游戏；双人邀请占用双方参与名额。
A测试只保留本次训练日志实际观察过反馈的好友边，B测试保留原test好友边；
B不代表好友关系未知或新用户冷启动。所有模拟反馈按明确概率缺失，未参与体验保留缺失。

完整工程以SHA256清单和实际恢复记录为验收依据。GitHub状态以 `audit/github_delivery.json` 为准，
仅有源码提交不等于大数据、模型及全部日志已上传GitHub Releases。

`scripts/upload_github_release.py`供本地已认证GitHub CLI继续上传四个ZIP并回下载校验使用。
本次只检查了该脚本的帮助入口，没有执行上传或下载；其回执的PASS范围是压缩包字节校验，
不是远端标签关联提交的额外认证。
