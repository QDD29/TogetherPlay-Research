# 《一起玩什么》本地少量复现

2026 年 11 月 4 日（香港时间）。范围为完整系统检查点恢复核验与联合评分器固定配置 GPU 重训。按最后一条指示，CPU 用于冒烟，正式训练和模型预测在 `cuda:0` 执行。SHA256、候选处理、独立指标复算和冻结贪心分配使用其原有的主机端逻辑。LightGCN 使用交付检查点恢复。

## 验收结果

| 项目 | 状态 | 实测与证据 |
|---|---|---|
| 原 ZIP 与解压基准 | PASS | 七个 ZIP 均在工作区。CPU 完整包为 249,791,434 字节，SHA256 为 `05dd3cabcbd641c02f89c6d232a5c2521b9c12d78c441a462c3f8f9c5d760f0b`，ZIP CRC 无失败，清单 3,243 项全部匹配。清单自身和 `SHA256SUMS.txt` 为两项未列入清单的成员。恢复目录与保留基准的原清单条目也均通过复核。见 `archive_integrity.json`、`archive_integrity_after.json` 和 `logs/integrity.stdout.log`。 |
| Windows 原样测试 | FAIL | 原命令记录 27 个测试条目，其中 1 个为 `test_protocol` 导入错误，原因是 Windows 缺少 Unix `resource`。见 `logs/tests_original.stderr.log`。 |
| Windows 兼容冒烟 | PASS | 同一测试入口使用外置兼容层后 48/48 通过。见 `logs/tests_windows.stderr.log`。 |
| 原版 CPU `run.py restore` | NOT VERIFIED | 原入口缺少 GPU 设备参数。本次正式恢复走隔离的 CUDA 适配入口，执行命令见 `run_summary.json`。 |
| LightGCN、V1 检查点恢复和独立核验 | PASS | 38 个联合评分标识、158,100 条 GPU 回放预测，最大差 2.3842e-7，所选动作全部相同。LightGCN 恢复嵌入最大差 2.8312e-7，V1 独立复算 1,280 市场。见 `restore/new_model_replay.json`、`restore/v1_*.json`。 |
| Guard 检查点恢复 | PASS | 重建投影后，38 个标识均匹配交付权重。见 `restore/constant_guard_replay.json`。 |
| Guard 独立核验 | PASS | 前后冻结身份检查、训练期投影、1,280 个市场及 92 次检查点回放均通过。GPU 回放最大预测差 1.0431e-7。见 `restore/guard_verification.json`。 |
| 正式 GPU 重训 01 | PASS | 随机初始化，完成 16 轮，验证选择第 11 轮。同步计时的训练段 5.477 秒，命令总耗时 39.320 秒。见 `gpu_repeat_01/`。 |
| 正式 GPU 重训 02 | PASS | 独立副本，随机初始化，完成 16 轮，验证选择第 11 轮。训练段 4.443 秒，命令总耗时 26.550 秒。见 `gpu_repeat_02/`。 |
| 两次 GPU 重训一致性 | PASS | 两次的 14 个 state_dict 张量（含缓冲区）、8,450 条验证预测逐元素相等。见 `comparison/gpu_comparison.json`。 |
| 两次 GPU 重训对交付 CPU 基准 | FAIL | 两次相对交付权重在 GPU 上重算的验证预测最大差均为 0.02870546095，超过原阈值 1e-6。见 `comparison/gpu_comparison.json`。 |
| 新模型接入推荐 | PASS | 从 GPU 第一次重训产物读取权重，GPU 执行 guard 投影与推理，三个指定市场均生成推荐并通过约束校验。三场选中动作集合均与交付 guard 有差异。见 `comparison/guard_and_recommendations.json`。 |
| GPU 算子及同检查点冒烟 | PASS | RTX 5070 Ti 上矩阵乘法输出和梯度分别为 4096 和 32。同一交付检查点在 CPU/GPU 的 256 条预测最大差为 1.77e-8。见 `gpu_repeat_01/gpu_result.json` 和 `gpu_repeat_01/same_checkpoint_smoke.npz`。 |

## 环境与执行方式

本机为 Windows 11、AMD Ryzen 7 9800X3D、RTX 5070 Ti（16 GB，计算能力 12.0）。`wsl.exe --list --verbose` 返回 WSL 未安装。四个已有虚拟环境的启动器均引用失效的 Microsoft Store Python 3.12.10。RecDiff 的 CUDA PyTorch 包可用，本次将其 `torch`、`torchgen` 和元数据复制成独立加载层，使用新建 Python 3.12.14 环境执行。NVIDIA 驱动 621.01，`nvidia-smi` 报告支持 CUDA 13.5，实际 PyTorch CUDA 运行时为 13.2。CPU 冒烟使用 PyTorch 2.15.0+cpu，GPU 正式运行使用 PyTorch 2.13.0+cu132。

核心依赖实际安装 NumPy 2.5.4、SciPy 1.18.1、pandas 2.2.3、scikit-learn 1.8.0、Optuna 5.0.0、psutil 7.2.2。Windows 官方 wheel 可用。Conda 在访问条款插件的用户缓存时遇到权限错误，后用 uv 部署独立解释器。直接 pip 下载在 SciPy 阶段滞留，改用 PyPI wheel 与已验证 SHA256 的 NumPy 缓存安装。完整依赖检查通过。见 `official_wheel_probe.json`、`environment.cpu.json`、`environment.gpu.json`、`requirements.*.txt` 和 `logs/`。报告/PDF、历史 XGBoost 所需依赖超出本轮范围。

主要安装命令如下。下载的五个核心 wheel 从 PyPI 版本接口取得并核验 SHA256，安装日志包含实际本地路径和版本。

```powershell
python -m pip --isolated install --no-cache-dir --index-url https://pypi.org/simple --target .togetherplay_work/uv_tool uv
& $uv python install 3.12.14 --no-bin
& $python312 -m venv .togetherplay_env
& .togetherplay_env/Scripts/python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
& $uv pip install --python .togetherplay_env/Scripts/python.exe --default-index https://pypi.org/simple @wheels 'psutil==7.2.2' joblib
& .togetherplay_env/Scripts/python.exe -m pip check
```

兼容层 `windows_compat/resource.py` 通过外部 `PYTHONPATH` 提供原入口使用的接口。Windows `PeakWorkingSetSize` 换算为 KiB 后，原代码再换算为 MiB，记录的是进程峰值 RSS。`environment.*.json` 另外记录读取时的当前 RSS。GPU 显存由 PyTorch 分别记录 allocated 和 reserved 峰值，与系统 RSS 口径分开。

源码核对表明原 `run.py refit` 固定读取默认配置，原 `restore` 也没有 CUDA 设备入口。本次使用 `gpu_check.py` 和 `restore_cuda.py`，按进程启用确定性算法及 IEEE FP32，设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。训练副本中的 `experiment.py` 只适配模型、输入、索引、CPU 可移植保存和同步计时。原始与执行版本 SHA256、补丁在各次训练目录中。恢复适配用冻结检查点在 CUDA 上推理，数值型 HGB 树在 CUDA 上按原节点阈值和缺失分支遍历。guard 独立核验用 POSIX 形式比较候选档案路径。执行版 SHA256 和差异保存在 `restore/`。

硬件和构建核对参考 [NVIDIA 计算能力表](https://developer.nvidia.com/cuda/gpus)、[NVIDIA CUDA 驱动兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)、[PyTorch 安装页](https://pytorch.org/get-started/locally/) 和 [PyTorch 构建矩阵](https://github.com/pytorch/pytorch/blob/main/RELEASE.md)。跨平台和跨设备的同种子执行可能产生不同结果，本次测量未分离 GPU、PyTorch 版本和平台的影响。[PyTorch 可复现性文档](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

## 已有检查点恢复

新建 `.togetherplay_work/restored_check`，CUDA 回放保留 V1 的原 `1e-6` 阈值及动作严格比较。V1 的 38 个标识包含 8 个 HGB，HGB 在 33,309 条候选上与存档预测逐元素相等，动作也相同。用 scikit-learn 1.8.0 载入 HGB 时，stderr 中未出现版本不一致警告。原本用于模型预测的 HGB 树遍历在 CUDA 运行，加载 pickle 和解析树节点在主机端执行。[scikit-learn 1.8.0 树预测源码](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/ensemble/_hist_gradient_boosting/_predictor.pyx)

V1 独立核验五个阶段均通过。LightGCN 在 GPU 重算传播及打分，检查 1,363,989 条训练边，复算 26,232 条用户排序指标。另核对 20 个可加对照市场、1,280 个原市场、1,739,085 条候选与 15,040 条分配记录。GPU 回放和独立指标复算的证据分别见 `restore/new_model_replay.json` 与 `restore/v1_*.json`。恢复副本中的原文件保持可校验，CUDA 适配代码单独记录，因此这里的通过范围是 Windows CUDA 兼容恢复。

Guard 核验开始和结束均通过 1,478 项 V1 冻结身份检查。独立验证 38 个标识在训练和预测验证输入上的投影不变性，累计 1,502,130 条模型输入，最大差为 0。复算 1,280 个 guard 市场，核对 1,743,905 条候选及 16,320 条分配。最后对 46 个检查点标识完成 92 次 GPU 回放，共 128,308 条预测，最大差 1.0431e-7，低于原 `1e-6` 阈值。guard 独立核验进程耗时 85.034 秒。见 `restore/guard_verification.json`。

## 两次 GPU 重训

coordination / TabM8，width 48、depth 2、dropout 0.05、学习率 0.001、batch size 512、训练预算 16 轮、seed 17、PyTorch CPU 线程 4。有效训练行 31,091，验证行 8,450，训练参数 14,080。每次峰值 CUDA allocated 为 123,703,808 字节，reserved 为 153,092,096 字节。

| 对比 | 参数及缓冲区最大 / 平均绝对差 | 验证预测最大 / 平均绝对差 | 选中 epoch |
|---|---:|---:|---:|
| GPU 01 vs 交付 V1 | 0.1235395111 / 0.0106528332 | 0.0287054610 / 0.0041070290 | 11 / 11 |
| GPU 02 vs 交付 V1 | 0.1235395111 / 0.0106528332 | 0.0287054610 / 0.0041070290 | 11 / 11 |
| GPU 01 vs GPU 02 | 0 / 0 | 0 / 0 | 11 / 11 |

上表的交付预测由本机 GPU 重新读取交付检查点并计算。直接比交付 Linux 存档数组，两次 GPU 重训最大预测差均为 0.02870546235，平均差为 0.00410702903。交付 V1 检查点本身在 GPU 重放对 Linux 存档的最大差为 5.96e-8。两个新 `.pt` 含各自训练计时，文件 SHA256 分别为 `6cfbfbf82f5985da1a7571d094fa0f82a150f648bf6851a1302d76db1d0f8984` 和 `6f08526e2b12d94c96e15d4788ff9d8fff4b314c684294c081d15dd57f1d8007`。状态一致性以张量和数组为准。逐轮验证 RMSE、训练损失和逐张量差异在 JSON 证据中。

## 新权重在三个固定市场上的推荐

读取 `gpu_repeat_01/refit_gpu.pt`，SHA256 同上。使用冻结的 mask `[132, 154]`，只清零 `core.layers.0.weight` 对应列。与交付 guard 对比，状态张量最大 / 平均绝对差为 0.1235395111 / 0.0106528332。8,450 条验证输入的八分支输出最大 / 平均差为 0.0878196061 / 0.0114621240，分支均值预测最大 / 平均差为 0.0287054610 / 0.0041070291。

每个候选档案都先与交付库存 SHA256 核对，然后用新 guard 在 GPU 推理。沿用冻结分配策略 `alpha=1`、`penalty=0`，实际所选动作经第二套独立贪心实现核对，并检验预算和参与者约束。

| coordination/B 市场 | 候选数 | 最大 / 平均预测差 | 新动作数 / 与交付共有 | 预算用量 / 上限 | 参与者冲突 |
|---|---:|---:|---:|---:|---:|
| 0 | 1,421 | 0.02151622 / 0.00446221 | 23 / 16 | 23 / 24 | 0 |
| 1 | 1,527 | 0.02847758 / 0.00473137 | 23 / 11 | 23 / 24 | 0 |
| 2 | 1,354 | 0.01936886 / 0.00417922 | 24 / 18 | 24 / 24 | 0 |

三个市场各自的候选预测、动作索引、游戏名称及模拟收益在 `comparison/`。这里的样本是三个冻结的离线模拟市场。

## 本机重跑

保留原 ZIP 和 `.togetherplay_work/baseline`。实际使用的入口为 `Rerun-TogetherPlay.ps1`，它调用同目录的 Python 辅助脚本。当前机器直接执行下方命令会在带时间戳的新目录重跑。可用 `-Phase smoke`、`-Phase train`、`-Phase restore` 单独执行对应阶段。

```powershell
& '.\local_reproduction_results\Rerun-TogetherPlay.ps1'
```

每个进程的实际命令、运行目录、时间和退出码见 `run_summary.json`。环境、基准大包和运行副本在压缩包外，新检查点、预测、复算证据和日志在结果包中。
