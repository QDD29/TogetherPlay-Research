# 可调参数与复现实验入口

不要直接覆盖本次冻结归档。复制为新实验目录后调整，保留现有结果作为参考。

## 两种完全不同的参数

**生成器参数**定义假设中的环境，不能按测试集上本方法的获胜程度挑选。入口是 `src/simulator.py` 的 `DEFAULT` 和 `World(..., params={...})`。体验机制在同文件的 `truth()`；事件引擎在 `src/event_engines.py`；合成人数规则在 `src/required_party.py`。

**模型与策略参数**用于提高训练和验证表现。搜索与选择只读取训练/验证；测试留出到冻结以后。

## 主要参数

| 类型 | 参数 | 本轮范围/取值 | 位置 |
|---|---|---|---|
| 生成器 | 社交作用 strength | 0–2 | pretest_addendum及World.params |
| 生成器 | 合成观测质量 observability | 0–0.95 | 同上 |
| 生成器 | 摩擦 friction | 0–1 | 同上 |
| 生成器 | 邀请递送 delivery | 0.15–0.95 | 同上 |
| 生成器 | 预先活动占用 organic | 0–0.8 | 同上，不等价于动态自然邀约网络 |
| 生成器 | 单曝光/额外关联费用 | 0.002–0.08 / 0–0.12 | 同上 |
| 生成器 | 冲突强度 | 0–1.5 | 同上 |
| 生成器 | 角色/任务专门化 | 0.5–4 / 1–8 | 同上 |
| 数据生成 | feedback、noise、mnar | 独立缺失/噪声/结果依赖缺失重训条件 | pretest_addendum.refit_stress |
| 神经模型 | width、depth | 32/64/96；1/2 | search.neural_params |
| 神经模型 | lr、weight_decay | 3e-4–0.02；1e-6–0.01，log采样 | 同上 |
| 神经模型 | dropout、experience_weight | 0–0.25；0.5–4 | 同上 |
| 神经模型 | batch_size | 512/1024/2048 | 同上 |
| 树模型 | learning_rate | 0.02–0.2 | search.tree_params |
| 树模型 | 叶数、深度、叶内最少样本、L2 | 7/15/31；3/5/不限；20–120；1e-4–10 | 同上 |
| 实验预算 | 搜索次数、日志数、验证市场数 | 本轮32次/研究、16k日志 | configs/protocol.json |
| 候选构造 | 每对好友的游戏数 | 1/3/8/16嵌套诊断 | retrieval_diagnostic.py |

`configs/protocol.json` 中的 model_search 是冻结范围说明；本版本实际模型建议范围写在 `src/search.py` 的两个参数函数中。只改JSON范围而不改这两个函数不会改变实际建议范围。次数、日志数和主测试种子则由相应脚本直接读取protocol。

示例接口（在项目根目录执行，产生的是新合成日志，不是新增真实观测）：

```python
import sys
sys.path.insert(0, "src")
from simulator import Inputs, World
D = Inputs()
world = World(D, "complement", 2027, params={
    "strength": 1.0, "observability": 0.8,
    "feedback": 0.6, "noise": 0.1,
})
batch = world.logged_pool(16000, 0, 2028)
observed = world.observe(batch, 2029)
```

该示例不运行模型训练，也不应将隐藏truth字段加入预测输入。未参与者没有活动后体验，参与后没有反馈的标签仍应保持缺失。完整重跑入口见README；当前固定核验器检查本次8机制和5种子的预期数量，改变实验设计后也必须相应修改数量断言并重新冻结，而不能静默跳过缺失运行。
