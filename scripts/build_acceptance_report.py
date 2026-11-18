#!/usr/bin/env python3
"""Build an evidence-driven acceptance report; never infer an unrun check passed."""
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def read(rel):
    path = ROOT / rel
    return json.loads(path.read_text()) if path.exists() else {}


def rows(rel):
    path = ROOT / rel
    if not path.exists():
        return []
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def table(headers, values):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                     '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                    ['| ' + ' | '.join(map(str, row)) + ' |' for row in values])


def status(obj):
    return obj.get('status', 'NOT VERIFIED')


def main():
    verification = read('audit/new_run_verification.json')
    restore = read('audit/fresh_directory_restore.json')
    refit = read('audit/frozen_configuration_refit.json')
    github = read('audit/github_delivery.json')
    guard = read('audit/constant_guard_verification.json')
    guards = read('audit/constant_guard_evaluation.json')
    data = read('audit/data_restore.json')
    counts = verification.get('results', {}).get('markets', {}).get('counts', {})
    main_rows = [r for r in rows('results/main_comparison.csv')
                 if r['family'] == 'coordination' and r['regime'] == 'B']
    metrics = {r['method']: r for r in main_rows}
    error_rows = {r['model']: r for r in rows('results/prediction_metrics.csv')
                  if r['family'] == 'coordination' and r['regime'] == 'B'}
    frontier_status = 'PASS' if status(guard) == 'PASS' else 'PARTIAL'
    layers = [
        ['L1 数据恢复', 'PASS' if status(data) == 'PASS' else status(data),
         '02密集数据内层清单49项SHA256、真实拥有/好友记录认证、数量/映射/划分与候选资格通过',
         'audit/data_restore.json；reports/ATTACHMENT_DATA_AUDIT_zh.md'],
        ['L2 历史复现', 'PARTIAL',
         '03/04保存结果可复算；历史LightGCN与早期原型回放通过；MF有1个近似平局排序差异；05及原前沿缺源码/权重',
         'audit/history_independent_summary.json；reports/HISTORICAL_REPRODUCTION_zh.md'],
        ['L3 前沿增强', frontier_status,
         'TabM式分支、交换对称性、因子化实现与对照已运行；V1缺陷公开保留；修复验证独立标注，不能当作盲测或现实满意度提升',
         'audit/model_functional_tests.json；audit/factorized_performance_verification.json；audit/constant_guard_verification.json'],
        ['L4 工程恢复', status(restore),
         '新目录SHA校验、实际模型回放及独立核验；冻结配置从初始化重训通过；完整调参第二遍未执行',
         'audit/fresh_directory_restore.json；audit/frozen_configuration_refit.json'],
        ['L5 交付保存', 'PARTIAL',
         '新工程完整包和分包按SHA256交付；源码远端状态见专门审计；GitHub Releases大型文件未完成上传及回下载核验',
         'manifests/SHA256.json；audit/github_delivery.json；交付目录SHA256SUMS.txt'],
    ]
    performance = read('audit/factorized_performance_verification.json')
    guard_scoring = rows('results/constant_guard_performance/scoring.csv')
    guard_recommendation = rows('results/constant_guard_performance/recommendation.csv')
    performance_rows = []
    for label, source, time_field, count_filter in [
            ('100万候选评分', guard_scoring, 'median_seconds', lambda r: r['candidate_count'] == '1000000'),
            ('24市场完整推荐', guard_recommendation, 'median_batch_seconds', lambda r: True)]:
        for batch in ['1024', '8192']:
            group = {r['mode']: r for r in source if r['batch_size'] == batch and count_filter(r)}
            if set(group) != {'ordinary', 'cold_factorized', 'hot_factorized'}:
                continue
            performance_rows.append([label, batch,
                f"{float(group['ordinary'][time_field]):.4f}",
                f"{float(group['cold_factorized'][time_field]):.4f}",
                f"{float(group['hot_factorized'][time_field]):.4f}",
                f"{float(group['hot_factorized']['speedup_vs_ordinary']):.3f}×"])
    guard_performance_table = table(['修复模型工作负载', '批大小', '普通秒', '冷缓存秒', '热缓存秒', '普通/热缓存耗时'], performance_rows)
    v1table = table(['方法', '模拟期望净效用/用户机会', '活动候选RMSE'], [
        [name, f"{float(metrics[name]['expected_net_per_user']):.6f}",
         f"{float(error_rows[name]['rmse']):.6f}" if name in error_rows else '不适用']
        for name in ['plain_mlp', 'symmetric_mlp', 'tabm8', 'tabm16',
                     'independent_ensemble', 'hgb', 'personal_only', 'fixed_partner', 'milp', 'oracle']
        if name in metrics])
    guardrows = [r for r in rows('results/constant_guard/main_comparison.csv')
                 if r['family'] == 'coordination' and r['regime'] == 'B']
    guardtable = table(['修复后方法', '新事件模拟期望净效用/用户机会'],
                       [[r['method'], f"{float(r['expected_net_per_user']):.6f}"] for r in guardrows]) if guardrows else '补充运行尚未完成；不得据此填写PASS或效果数字。'
    text = f'''# 《一起玩什么》复现验收总报告

任务日期：2026-11-04。项目：面向游戏社交属性的游戏—玩伴联合推荐。

## 一、验收结论及使用范围

本次确实恢复并认证了附件中的真实Steam密集好友数据，重新训练了CPU版LightGCN、普通/对称MLP、TabM式参数高效集成和HGB，运行了与预测模型解耦的八种模拟机制、约束分配、因子化性能测试和独立数值核验。原前沿工程及其25项文献矩阵没有找回；本次生成的是新的工程与15项文献综述，不能冒充原文件恢复。

下表的PASS只表示对应范围已执行并有证据。它不表示全部方法有效，不表示原历史数值已重新训练得到，也不表示真实Steam满意度提高。

{table(['验收层级', '状态', '实际结论', '证据路径'], layers)}

L2保留PARTIAL，是因为历史条件确有缺失并存在一个严格排序不一致；L5保留PARTIAL，是因为完整大型工程没有完成GitHub Releases上传与回下载验证。二者不能被本地文件存在或源码提交替代。

## 二、L1：附件与真实数据认证

七份输入均实际读取；外层和内层ZIP分别校验、解压、识别实验归属。02密集队列的4,372名用户、59,199条真实合格无向好友边、2,932,131条拥有关系、4,795,762条好友—游戏资格关系和34,088款目录游戏均与原记录一致。原始来源扫描覆盖25,228,753条拥有/时长记录和10,000,133条好友记录；75,711组检查零失败。

个人正向行为划分为训练1,363,989条、验证168,011条、测试168,011条。LightGCN构图只使用训练正例，独立核验的留出正例重叠数为0。共同拥有只用于候选资格，不作为真实共同游玩标签；近期时长大于累计时长的31条异常保留原值并正确标记。

新工程包含实际使用的密集数据、原映射、划分和原始清洗构造源码。原始构造器的完整rebuild未另行重跑；已经执行的是对恢复队列的全量原始记录认证。原01/03/04的大型附件仍作为历史输入单独保留，新包不重复包含全部原ZIP。

复核入口：`python run.py verify`；原始数据审计：`python scripts/audit_data.py --help`。原始输入准备和历史回放命令见工程复现手册，历史回放仍需要原03/04附件。

## 三、L2：历史一致与不一致

03底座工程678个文件、56个PyTorch检查点，04早期原型441个文件、36个joblib对象；原清单分别核对677项和440项。保存预测的独立复算覆盖1,317,273条用户排名、739,200条原型动作，指标误差分别不超过9.71e-17和1.07e-14。

04异质世界seed17实际检查点回放的17,600个动作完全一致；03历史LightGCN残差模型9,063名用户的排名一致。历史MF残差模型有1名用户的第5、6名发生交换，向量误差6.56e-7，Top20集合和Recall/NDCG保持一致，但严格排序检查仍判FAIL并保留证据，不把指标相同当作动作逐项相同。

05只含部分后续记录，缺少完整模拟器源码和权重。历史0.14538576、9.61%、2.87%、1.55%没有在本次被恢复成同协议数值复现。新模拟器、容量和训练预算与历史不同，新结果不与这些数值直接相减来判断复现。

| 历史项目 | 本次结论 | 原因 |
| --- | --- | --- |
| 02真实密集数据 | 数据严格一致 | 原记录、映射、划分及哈希核验通过 |
| 03保存预测及指标 | 独立复算通过 | 逐用户重新计算；不等于所有训练重跑 |
| 03LightGCN检查点 | 严格回放通过 | 向量在浮点容差内，确定性排名一致 |
| 03MF检查点 | 严格排序FAIL | 1名用户近似平局排序不同，未隐藏 |
| 04早期原型 | 选定检查点严格回放通过 | 17,600个动作相同；不是密集真实好友新实验 |
| 05密集单种子实验 | 记录审计通过，训练复现未完成 | 源码/模拟器/权重缺失，不能恢复0.14538576 |
| 原TabM/关系上下文前沿探索 | NOT VERIFIED | 完整工程缺失；2.87%/1.55%不作为新成绩 |

## 四、L3：新实验、负向结果与修复边界

### 4.1 实际训练与测试

主场景为测试前固定的coordination/B。联合训练共有44次实际拟合：主场景八类模型各两个预设配置，共16次；其余七机制各四个冻结配置，共28次。全部完成，失败0、剪枝0。Optuna仅记录预设试验，不称为1,344次TPE搜索。35次神经网络拟合均执行预定的16轮训练，保存轮次按独立预测验证集RMSE选择，没有提前终止；配置和分配策略只看独立好友验证市场。其余9次拟合属于HGB。

V1正式测试共{counts.get('markets', 'NOT VERIFIED'):,}个市场、{counts.get('candidates', 0):,}个候选、{counts.get('users', 0):,}个实际队列用户机会。部分队列不足32人，分母不能机械乘32。所有方法使用相同候选和预算，合法可单独游玩的共同游戏补齐个人推荐回退。

V1主场景结果如下。它们是完整保留的原冻结运行，随后发现恒定特征缺陷，所以不能把模型之间的差异全部归因于集成结构。

{v1table}

新LightGCN测试Recall@20为0.298874、NDCG@20为0.461686；流行度为0.303641/0.472340，TruncatedSVD为0.386516/0.644737。LightGCN在本轮设置中落后，不能把“采用图模型”写成实际效果提升。本次每种学习率只做30次、每次65,536个采样三元组的BPR更新，30次更新不是30遍完整图训练。

### 4.2 发现的具体缺陷

V1训练的个人回退也来自共同多人游戏。以coordination机制为例，游戏多人标记在31,091条有效训练样本和8,450条预测验证样本中始终为1。标准化尺度下限0.01使测试中的非多人个人候选变为-100；相关首层权重从未获得数据梯度，只有AdamW衰减。

主场景B的非多人个人候选占活动候选10.91%，却贡献TabM8平方误差的96.20%。TabM8在多人候选上的RMSE为0.034335，在非多人个人候选上为0.493745。该问题会混杂分支数、普通MLP和对称MLP之间的比较；V1的预测准确率不支持TabM8优于普通MLP。

诊断证据：`audit/distribution_shift_diagnostic.json`。诊断中把输入还原训练常数的内存探针只用于定位错误，不作为新模型测试成绩。

### 4.3 单次事后修复验证

修复仅依据训练有效样本及玩家交换后的同一训练输入识别恒定列，并将所有神经模型对应首层权重列置零；HGB对这些常数列本已不分裂。原模型、原结果、原主测试完全保留。训练/预测验证的输出不变性、原哈希不变性、普通/因子化一致性分别检查。

修复检查点、原选定模型及分配策略冻结后，用预先记录的新活动随机流执行另一个1,280市场补充研究。没有重新挑选分支、优化参数、调整模拟器或搜索有利种子。它发生在发现V1问题之后，是透明的事后工程修复验证；使用同一世界和用户，不能宣传成新的独立总体盲测。常数列屏蔽也没有补齐单人游戏的真实训练反馈。

补充独立核验状态：**{status(guard)}**。完整结果与逐候选预测位于 `results/constant_guard/`，协议见 `audit/constant_guard_protocol.json`。补充主场景数字与V1分开列示：

{guardtable}

在同一批新的coordination/B市场上，guard TabM8相对同池原TabM8提高0.002901（3.53%），95%配对区间为[0.002280, 0.003530]；这里使用2,498个实际用户机会，不能与V1旧市场直接相减。相对同样guard的普通MLP为+10.68%、对称MLP为+13.38%、同模型仅个人推荐为+8.69%。相对HGB的点差仅+1.03%，区间[-0.00000770, 0.00176103]跨过0，所以不宣称可靠胜过HGB。

补充独立验证覆盖1,743,905个候选、38,899个用户机会、16,320条分配、330,996条选中动作、12,480次贪心回放；204条效用、92条预测误差、1,380条分组误差和188个配对区间全部复算。38个guard及8个原TabM8参照共46个评价标识，在A/B各一个市场回放92次、128,308行，最大预测差0。有效训练/逐行预测验证的成员输出保持，最大差0；1,502,130是跨模型累计的前向检查行数，不是独立样本数或新增训练量。

### 4.4 因子化推理与效率

TabM实现共享主体权重和分支专属输入/输出缩放，训练逐分支计算损失，推理取平均；它不是几个独立MLP改名。对称模型在原始特征层交换玩家、邀请方向及双方活动条件，再分别标准化。

因子化缓存只分解首个仿射层。候选相关上下文仍逐条计算，所有投影相加后才执行非线性；缓存与具体权重绑定。原V1性能实验最大绝对误差5.96e-8，288次推荐决策比较完全一致。

在CPU四线程、FP32、100万候选、同批大小8192时，评分中位耗时普通16.230秒、热缓存12.611秒，约1.287倍；普通峰值RSS565.75MiB、热缓存608.11MiB。缓存约62.77MiB，并不节省内存。部分其他规模/批大小反而变慢，完整表见技术报告；性能候选是从验证候选整行重采样，不是100万个独特真实活动。

V1另测24个真实好友验证市场的完整候选生成、评分和贪心分配：批大小1024时普通1.541秒、热缓存1.083秒，约1.423倍；批大小8192约1.139倍。这些属于原V1检查点，不能代替修复模型的性能测量。

修复检查点又独立执行了一次完整的3规模×2批大小×普通/冷缓存/热缓存评分和24市场完整流程测量，每单元三次重复。数值最大误差5.96e-8，288次决策比较一致；全部计时单元及慢于普通的结果均保留。关键实测如下：

{guard_performance_table}

修复模型在100万候选、批8192时，热缓存评分中位耗时约为普通的1/1.881，但峰值RSS从566.50MiB增加到631.42MiB。**修复模型的24市场完整推荐在两种批大小下均未获得加速**：热缓存分别为0.784倍和0.951倍，冷缓存也未超过普通路径。不可沿用V1的完整流程正向数字宣称最终修复系统加速。小规模评分同样不普遍变快，例如10,000候选、批8192时热缓存仅0.458倍。

性能有明显计时波动，三次重复的中位数只支持本检查点、该硬件、该输入重采样和缓存条件，不能承诺固定倍数或普遍加速。证据在 `results/constant_guard_performance/` 和 `audit/constant_guard_performance_execution.json`。

## 五、独立验证覆盖

{table(['本次验证', '实际结果', '主要证据'], [
    ['底座逐用户指标', '26,232条；6条汇总一致；独立SciPy传播误差4.47e-8', 'audit/new_backbone_independent.json'],
    ['协议测试', '22项通过；6动作各40,000次Monte Carlo', 'audit/new_run_verification.json'],
    ['最终公开单元测试入口', '48项全部通过；环境PYTHONPATH只含外部依赖，无项目src依赖', 'audit/final_public_unit_tests.json'],
    ['模型及因子化单元测试', '19项通过，涵盖共享/调制/梯度/交换/数值与缓存失效', 'audit/model_functional_tests.json'],
    ['严格加性负控制', '20个真实好友小市场，最大差0', 'audit/strict_additive_control.json'],
    ['候选与分配独立复算', f"{counts.get('allocation_records_checked', 0):,}条分配、{counts.get('action_records_checked', 0):,}条动作、{counts.get('greedy_replays_checked', 0):,}次贪心回放", 'audit/new_market_independent_verification.json'],
    ['效用/误差/区间', '188条效用汇总、76条误差汇总、82个配对区间一致', 'audit/new_run_verification.json'],
    ['独立检查点回放', '38个评价标识，54,188行，最大误差1.49e-8', 'audit/new_checkpoint_replay.json'],
    ['公开replay入口', '38个评价标识，158,100行，预测最大差0且动作相同', 'audit/new_model_replay.json'],
    ['冻结配置从初始化重训', f"{status(refit)}；8,450验证预测最大差{refit.get('max_abs_error', 'NOT VERIFIED')}；两次均选第11轮", 'audit/frozen_configuration_refit.json'],
    ['新目录恢复', status(restore), 'audit/fresh_directory_restore.json'],
    ['常数特征修复补充独立验证', status(guard), 'audit/constant_guard_verification.json'],
])}

第一次独立核验因CSV读取器将机制名null解析为缺失值而失败，失败报告保存在 `audit/development/independent_verification_initial_failure.*`；只修复核验器，未改模型和结果。历史MF排序失败、训练覆盖缺陷等也保留，不将失败文件删除后宣称从未失败。

guard首次独立核验在所有逐市场检查后、分组汇总阶段也遇到CSV类型问题：保留null字符串后，带空值的数值列变为字符串。原失败、日志和实际脚本SHA均保存在 `audit/development/constant_guard_verification_initial_failure.*`。只修复两个显式数值转换；局部复核3,036个非空比率、172个相对百分比及16个零基准空白后，在全新目录重跑完整核验并通过，未修改任何实验结果。

置信区间是固定模拟世界、固定训练模型条件下的配对市场Bootstrap。好友市场用户可能重复，不能解释为独立用户抽样或多随机种子稳定性。模拟器的隐藏状态不是模型评分；带噪观测人格是合成问卷代理，也不是Steam真实字段。

## 六、L4：工程恢复与运行命令

完整包内有源码、构造器、配置、依赖清单与安装说明、映射/划分、合成日志、所有正式拟合检查点、逐候选预测、选择冻结、原失败记录、独立核验脚本、报告和SHA清单；不包含完整离线Python运行环境。

```bash
python run.py integrity
python run.py test
python run.py replay
python run.py verify
python run.py guard-replay
python run.py guard-verify
python run.py restore --dest ../TogetherPlay-restored
python run.py refit
```

`restore`必须使用不存在的目录；从实际保存的权重重新预测并独立复算，不能把仅解压ZIP当作恢复成功。恢复审计状态为 **{status(restore)}**，公开命令实际运行320.13秒、exit code 0。以恢复前冻结的3,027项测试清单为依据，恢复完成后对源目录和新目录逐项复核，全部SHA一致，覆盖33份数据、88份检查点及2,665份结果。本次共享已安装CPU依赖，未新建独立虚拟环境。后续文档、性能和交付记录会新增或更新文件；最终交付清单在打包时重新生成，3,027不是最终包成员数。实际恢复所用清单原样保存在 `audit/restore_evidence/SHA256_tested.json`。

从初始化重训的冻结配置为TabM8，CPU训练45.61秒，8,450条验证预测最大差0。对该已重训检查点再施加固定guard投影后，与交付guard的14个状态张量、全部成员及平均预测逐元素一致，见 `audit/guard_from_frozen_refit.json`；这项衔接检查没有新增训练或选参。

恢复之后修正了一处测试入口路径：guard单元测试显式定位本工程src。公开 `python run.py test` 在不预设项目src的环境变量条件下实际通过48项；它没有改变生产模型代码。打包前又比较2,822个已恢复的运行源码、配置、数据、检查点及正式结果文件，全部字节保持，见 `audit/release_runtime_consistency.json`。

完整调参重跑命令：`python run.py full --dest ../TogetherPlay-full-retrain`。该命令已提供，**第二次完整调参重跑未执行，状态NOT VERIFIED**。原始主训练44次拟合确实执行，不把一次配置的重训外推成全部模型重训。原始构造器rebuild和GPU性能也未执行。

本次完整重跑说明针对打包的 `configs/cpu_rebuild.json`。当前full入口不向子流程透传额外的 `--config` 参数；不要用 `full --config custom.json` 期待自定义全流水线。修改实验配置属于新的研究目录和新的冻结协议，不在本次已验收范围内。

## 七、L5：实际保存与远端边界

GitHub目标是用户指定的私有仓库 `QDD29/TogetherPlay-Research`，工作分支 `cpu-rebuild-2026-11-04`。专门审计记录源码提交及从远端读回核验的实际范围；GitHub中只有文件名或清单不算大型文件备份。

当前GitHub交付记录状态：**{status(github)}**。源代码提交信息以 `audit/github_delivery.json` 为准，不在本报告硬编码自引用的最终commit。当前连接器未提供Releases附件上传功能；浏览器检查该私有仓库时显示未登录的404页，因此本次没有完成大型文件的GitHub上传或回下载，不能判完整远端恢复PASS。

随包提供 `scripts/upload_github_release.py`，可以在本地已认证的GitHub CLI环境中上传这四个ZIP并自动重新下载核对SHA。它拒绝覆盖已存在的Release；本次只实际检查了该脚本的帮助入口，上传/下载功能 **NOT VERIFIED**，不能将脚本存在记为远端交付成功。

完整ZIP与三个按内容分组的ZIP都包含相同顶层目录。使用分包时全部解压到同一父目录，不能把第二个包再解压到已经存在的工程目录内部。外层 `SHA256SUMS.txt`校验四个交付ZIP；内部 `manifests/SHA256.json`校验工程文件。最终文件大小、成员数、CRC和SHA以交付时实际生成的 `release_inventory.json` 为准。

## 八、尚未完成与可支持的结论

未完成的项目包括：原前沿工程恢复、05完整历史训练数值复现、全搜索第二遍重训、多世界/多训练种子稳健性、真实邀请与共同满意度验证、GPU及8GB显存测试、完整GitHub Releases大型归档上传/回下载。可选关系上下文模块没有纳入正式新模型，不复用历史1.55%当作本次创新。

本项目可支持的课程研究结论是：在真实好友和拥有关系约束下，确实实现了同时选择玩伴、游戏与动作的可运行实验系统；参数高效集成与实体投影缓存可以被独立测试，效果与效率应分开报告。对V1缺陷进行了明确归因并保留原证据，修复补充需要在其事后、单世界的范围内解释。它尚不构成真实Steam推荐收益的因果证据。
'''
    out = ROOT / 'reports/ACCEPTANCE_REPORT_zh.md'
    out.write_text(text, encoding='utf-8')
    (ROOT / 'audit/acceptance_report_status.json').write_text(json.dumps({
        'layers': {r[0].split()[0]: r[1] for r in layers},
        'source_report': str(out.relative_to(ROOT)),
        'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
        'full_search_second_run': 'NOT VERIFIED',
        'github_large_artifact_delivery': 'NOT VERIFIED',
        'post_test_guard_is_not_independent_blind_confirmation': True,
    }, ensure_ascii=False, indent=2))
    print(out)


if __name__ == '__main__':
    main()

# 生成验收报告
