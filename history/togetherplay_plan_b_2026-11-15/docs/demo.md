# 本地冻结数据演示

> 2026-11-15：用户要求先不设计演示页面。本项已停止，现有草稿不纳入本轮交付与验收，不再继续页面开发。以下仅保留未交付的导出器说明。

在标签、TabM-style K=8 测试预测及完整实验汇总完成之后运行：

```powershell
python -m planb.export_demo
```

生成 `demo/index.html`，双击即可浏览。文件内嵌所有需要的测试数据、样式与脚本，无 CDN、API、外部字体或网络请求。切换情境、动作、测试分组与页面只读取冻结记录，不执行 LLM 调用、不训练模型、不运行 CPU/GPU 推理。它不是新的在线推荐系统。

三个页面：

- **行动实验室**：选择测试情境与动作，查看 u/v Persona、离散回应及理由、五状态、体验评分、净收益，以及已保存的 TabM-style K=8 预测；同情境完整动作表可切换比较。
- **模型对照**：从 `results/summary.json` 展示每个已完成变体的分组 MAE、RMSE、Top-1、成对排序及 MILP 实际净效用。不补造缺失指标。
- **证据与边界**：显示生成/重放审计、文件 SHA-256，以及合成标签与真人行为的区别。

导出器只用 Python 标准库。必需源文件是 `data/contexts.jsonl`、`labels/actions.jsonl`、`labels/traces/<trace_key>.json`、`results/tabm8/predictions.jsonl`、`results/summary.json`；若存在则读取 `audits/generation.json` 和 `audits/cache_replay.json`。导出前核对 PASS 状态、标签文件哈希、预测与标签的真实 y 一致、完整测试动作分组、trace 的状态和对应关系。缺失结果会明确失败，不用样例数据填空。

页面保留原始 LLM 理由，因此小模型的语义不一致也会原样出现；展示不是行为质量认证。五状态及收益采用冻结环境结算。TabM-style 指仓库的 BatchEnsemble 改写，不声称官方库复现。

导出是离线静态构建，不修改源数据、标签、缓存或模型权重。重新导出会原子替换 `demo/index.html`；请在实验文件完整落盘后操作。浏览器视觉与交互检查由主任务完成。
