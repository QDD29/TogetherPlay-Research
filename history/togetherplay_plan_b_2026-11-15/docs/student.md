# 学生回归、分组评价和市场优化

`planb.student` 是独立的 TabM-style BatchEnsemble 实现，复用原工作区 `baseline/src/togetherplay/models.py` 中三个核心类的代码；不是官方 TabM 包，也不宣称复现论文配置。原代码只读取并复制，运行时不导入或写入原目录。主模型直接回归环境已扣成本的 `y`，每个分支分别接受 MSE 监督，推理取均值。已知 `none` 外部选项在推理时严格设为零。

默认配置：种子 17、宽度 64、深度 2、K=8；可使用宽度 48，K=1/8/16 和普通 MLP。`rank_weight>0` 增加同 context 内非并列动作的成对逻辑损失；`ablation=noPersona` 删除双方兴趣、疲劳、信任、协调容忍、角色、风格、难度偏好、可用时间及重合量，保留训练历史表征与客观规则占用；`noMemory` 删除四个冻结记忆计数。具体保留列写入每次 provenance。全部批次按 context 聚合，避免排序项意外跨情境。增强选项只提供实现，不代表已运行或有效。

`train_student(train_rows, validation_rows, output_dir, config)` 返回模型。每行含 `context_id, split, action, y, X_pre`；X_pre 必须由 `data.pre_features` 生成的有限数值字典提供，不接受后验字段。训练只接收 train，早停只接收 validation，禁止相同 context 跨组。均值/标准差仅由训练特征计算。模型选择只依据验证 MSE，最优权重保存在 `best.pt`，同时保存训练日志和含输入哈希、参数数、显存、CUDA 同步训练时间的 provenance。

正式深度模型训练与推理必须使用 CUDA；缺少 CUDA 直接报错。只有显式 `smoke=True` 才能运行 CPU 正确性测试。所有种子固定为 17。`train_baselines` 计算训练集全局均值/动作均值，属于描述性统计。CPU HGB 标记未执行，避免违反正式模型仅 GPU 的要求。

`evaluate_student(model, rows, output_dir)` 仅接受 test_A/test_B，检查与训练及验证 context 不重叠，并分别输出 MAE/RMSE、context 宏平均 Top-1、Pairwise Accuracy 和所选动作后悔值。真实并列不纳入成对准确率，预测并列计半分；Top-1 命中任一真实最高收益动作即成功。参数规模只计学生 scorer，不计冻结 LightGCN。CUDA Events 计时经过预热和同步，仅衡量已驻留 GPU 的批次评分；另记录包含预处理及所有计时重复的总墙钟时间，不能把两者混作端到端服务延迟。

`evaluate_markets(predictions, markets)` 使用声明的 market context 集合、实际 roster 人数及曝光预算。个人推荐事前占用 u，其余非空动作占用 u/v，即使教师拒绝也不改变事前冲突约束。曝光单位 none=0、personal/invite=1、independent/linked=2；货币成本已经包含在 y 中，优化时绝不重复扣除。Greedy 使用预测净值/曝光数排序；MILP 用相同用户冲突、context 互斥与预算约束求解。确定性 CPU HiGHS 是离散优化器，不是正式神经模型训练。

仅完整覆盖某市场全部 context 和全部合法动作的冻结标签表能得到 `full_frozen_teacher_oracle`。缺失标签则不报告完整 oracle gap；求解器未证明最优也不会冒称最优。实际效用始终用选中动作的冻结 y 求和，再除市场实际人数；包括个人动作和单侧邀请限制基线。置信区间对市场进行 seed=17 的 bootstrap，反映固定合成世界中的市场差异，不代表真人总体或教师生成随机性。

独立 CPU smoke 测试：`python -B -m unittest discover -s tests -p test_student.py`。覆盖分组泄漏、none=0、预算 0、用户冲突、完整 oracle 上界、成本不重复扣除、分支损失和 CUDA 防回退。真实数据正式拟合由主流程在标签冻结后执行。
