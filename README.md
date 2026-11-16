# TogetherPlay Research｜一起玩什么

## 2026-11-16 新分支交付

本分支新增好友情境属性模型、Luna medium 模拟反馈、GPU 对照实验及完整 ZIP。请先阅读 [本轮交付索引](UPLOAD_INDEX.md) 和 [主结果汇总](togetherplay_plan_b_social_2026-11-16/reports/主结果汇总.md)。代码、模型与报告可直接浏览；完整数据和缓存见 [本轮存档](archives/TogetherPlay_PlanB_Social_2026-11-16.zip)。未包含 API key 或加密凭据。

下方 2026-11-03 状态描述仅针对当时的历史材料，不代表本轮 ZIP 的上传状态。

面向 **Steam 游戏—玩伴—推荐动作联合推荐** 的课程研究材料归档。

> **归档状态（2026-11-03）**：已提交文字交付说明、SHA256清单和现存实验文档。**大体积ZIP、模型权重和PDF尚未通过GitHub上传**；在仓库的 Releases 页面看到实际附件之前，不能视作归档完成。

## 研究任务

从真实 Steam 用户—游戏拥有关系和真实好友图生成合法候选，学习个人兴趣；通过模拟器构造现实中不可直接观测的邀请接受、共同参与与活动体验，联合选择 **(玩家, 玩伴, 游戏, 推荐动作)**，并考虑预算、冲突和个人回退。

真实好友不代表真实共同开局；报告中的模拟效用也不代表真实用户满意度。

## 文件与来源

- [现存材料交付说明](docs/现存材料交付说明.md) — 六个分类包的来源、内容与缺口。
- [六个包的SHA256](manifests/TogetherPlay_SHA256SUMS.txt) — 文件完整性校验标准。
- [密集好友数据集说明](docs/密集好友数据集说明.md) — 构造口径与数据特征。
- [密集好友单种子实验](experiments/dense_single_seed/README_zh.md) — 历史实验的使用范围。
- [方法定义](experiments/dense_single_seed/METHODS_zh.md) — 模拟与模型边界。
- [上传大文件的PowerShell脚本](scripts/publish_release.ps1) — **在已下载完整ZIP且安装了GitHub CLI的本机**运行。

## GitHub 分卷上传／自动恢复（2026-11-04）

**已提交工具与自动合并工作流，但ZIP字节尚未上传，Release仍为空。**

- [分卷上传和合并操作指南](docs/分卷上传与GitHub合并指南.md)
- [本机一键上传分卷](scripts/upload_parts.ps1)（需要GitHub CLI与本地34个分卷）
- [GitHub Actions自动合并](.github/workflows/reassemble-togetherplay.yml)
- [SHA256＋ZIP CRC重建程序](scripts/assemble_release_parts.py)

恢复工具在GitHub服务器上运行；但GitHub无法从ChatGPT的临时沙箱直接下载原始分卷。必须先由可访问文件的本机上传附件。

## 分类材料（需要实际上传为Release附件）

| 编号 | 文件 | 大小（约） |
|---|---|---:|
| 00 | TogetherPlay_00_Reports_and_Code_Index.zip | 9.45 MB |
| 01 | TogetherPlay_01_Raw_Steam_and_Provenance.zip | 177.25 MB |
| 02 | TogetherPlay_02_Dense_Friends_Dataset.zip | 136.58 MB |
| 03 | TogetherPlay_03_Backbone_Experiments.zip | 241.91 MB |
| 04 | TogetherPlay_04_Early_Joint_Prototype.zip | 123.57 MB |
| 05 | TogetherPlay_05_Later_Experiment_Records.zip | 1.77 MB |

**请勿将上述大ZIP直接提交到Git历史。** 对于大文件，使用私有仓库的 GitHub Releases；本连接器只能提交UTF-8文本，不能上传Release二进制附件。

## 核验与复现

必须先检查 SHA256，再按照对应分支README复现。不同匿名用户命名空间不可直接合并。原始权重只从可信、经哈希核验的归档载入。

## 未找到的材料

2026-11-02真实好友主实验全包、后续多模拟器与密集好友单种子轮次的完整代码/权重/逐条日志、以及最新前沿增强分支的完整工程及报告**当前均未找到**。仓库中的交付说明保留此限制，避免将旧原型混作最新实验成果。

*这是私有研究仓库；对外公开前还需逐项核查原始数据来源许可。*
