# GPU 运行的方案 A

方案 A 的 Windows GPU 复现工程。提供冻结检查点回放、独立结果核验、固定配置重训和 CPU 冒烟测试。正式回放和重训使用 CUDA，固定种子 17。LightGCN 使用交付权重；重训针对固定配置的联合评分模型。

- [运行脚本](Run-GPU-PlanA.ps1)
- [模型源码](baseline/src/togetherplay)与[配置](baseline/configs)
- [数据](baseline/data)、[模型权重](baseline/checkpoints)和[用于核验的结果](baseline/results)
- [实测报告](evidence/LOCAL_REPRODUCTION_REPORT_zh.md)与[两次重训对比](evidence/comparison/gpu_comparison.json)

## 运行方法

实测环境为 Windows、Python 3.12.14、RTX 5070 Ti、PyTorch 2.13.0+cu132。GPU 适配保持原复现的 `sm_120` 设备要求。准备这个 CUDA 版 PyTorch 后，在同一个 Python 环境安装其余依赖：

```powershell
python -m pip install -r .\gpu_plan_a\requirements.txt
.\gpu_plan_a\Run-GPU-PlanA.ps1 -Phase restore
.\gpu_plan_a\Run-GPU-PlanA.ps1 -Phase train
```

`restore` 回放原权重并核验结果，`train` 重跑两次固定配置训练并对比结果，`smoke` 执行兼容性测试和文件校验。运行输出默认写入 `gpu_plan_a/runs/`。已有虚拟环境可以通过 `-Python` 指定；本机单独保存的 CUDA PyTorch 可以通过 `-GpuOverlay` 指定。正常安装 CUDA PyTorch 的环境可省略该参数。

回放复核保存的结果。既往两次 GPU 重训彼此一致，与 CPU 交付基准的预测仍有差异，具体数值见实测报告。复现使用冻结数据和模拟反馈，无需调用 API。原始交付包、环境二进制、历史原型、演示素材和文档生成工具不随此目录分发。
