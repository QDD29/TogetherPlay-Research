# Steam 共同体验与曝光协调：实际可运行研究原型

**数据性质**：真实用户—游戏图、游戏元数据、拥有集合和已训练LightGCN表示；所有伙伴关系、共同体验、接受、时间重合和推荐响应均为模拟。不是真实好友实验或线上因果结果。

本包是一个独立新分支，不覆盖之前的LightGCN残差扩散项目。当前不使用扩散模型，不调用收费API，不启动LLM模拟器或多代理。已在CPU Linux Python3.13.5测试。Windows可使用WSL2；原始资源监控使用resource模块，未声称原生Windows无需适配。图形字体不随包分发，绘图时请用本机中文字体替换路径。

## 最快回放
```bash
cd steam_joint_coordination
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
python src/replay.py
```
回放现成异构机制seed17：重新产生同一批测试情境，恢复本包模型，验证全部11种策略的17600条动作完全相同，并核对双方拥有集合。模型/数据来源由manifest.sha256校验。joblib文件只能载入本包已核验的可信来源，不运行未知pickle。

## 完整重跑
先复制工作目录，避免覆盖打包中的历史结果。所有命令是已经实现的脚本，而非待开发CLI。
```bash
python src/prepare.py            # 从本包原始矩阵、内容、固定LightGCN权重重建数据并回放个人推荐
python src/run_all.py            # 主实验：6世界×3种子；附带2种迁移×3种子
python tests/check.py            # 62项程序/预算/公式/隔离检查
python src/mechanisms.py         # 伙伴、对称性、动作选择消融；并列分数敏感性
python src/smooth_sensitivity.py # 完整6世界×3种子平滑分数映射补充实验
python src/opportunity_diagnostic.py # 额外检验“共同才合适”识别与实际选择来源
python src/analyze_verify.py     # 独立重算指标、预算/哈希检查及区间汇总
python src/replay.py
```
初次运行前确保数据文件齐全。已含实际需要的所有缓存和源矩阵，本包不需要另行下载Steam网页。没有新LightGCN训练命令，因为本轮明确复用原权重。若要重训LightGCN，另用历史实验包的训练器并冻结新表征，不得称作与本包完全等价。

## 文件入口
- REPORT_zh.md：正式中文报告和已完成/未完成范围。
- literature/literature_matrix.csv：19条原始研究记录及阅读层次。
- configs/protocol.json：主实验冻结协议。
- provenance/IMPLEMENTATION_SCOPE.md：实现、论文适配与推断边界。
- results/all_results.csv：主实验、迁移及平滑敏感性462行结果。
- results/world_summary.csv：逐世界与策略的三个种子均值/标准差。
- results/paired_session_contrasts.csv：逐种子条件模拟会话配对区间。
- results/mechanism_ablations.csv：81组探索性机制/动作对照。
- results/tie_sensitivity.csv：135组并列次序敏感性结果。
- results/all_ope.csv：已知随机记录概率下IPS/DM/DR诊断。
- results/independent_verification.json：739200条决策的独立汇总核验。
- results/data_audit.json、portable_replay.json、resources.csv：数据、回放和RAM记录。
- configs/real_data_schema.json：后续真实共同参与日志的最小字段契约；不代表已有这些数据。

## 评价口径
相同会话内16对互不重叠用户，每对8款双方拥有的合作标签游戏；总曝光上限24。动作是无干预/个人推荐/单侧邀请/双侧独立/双侧关联。额外关联成本0.012，单曝光成本0.008均是模拟单位。净收益不是实际满意度百分比。
用户按模拟训练/验证/测试隔离，但LightGCN在这些用户的既有个人行为上训练过；不声称真正用户冷启动。模拟世界种子不等于新LightGCN训练种子。

## 关键边界
当前优化器只在预先配好的互不重叠参与对之间选游戏和曝光动作，不选择整个好友网络的配对。模型护栏是点估计阈值，不是任何用户绝不受损的保证。部分公共上下文和单人响应校准由模拟器提供。大规模真实好友可用性、可靠共玩体验、重叠网络干扰和长期效果均未验证。
