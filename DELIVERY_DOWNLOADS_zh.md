# 《一起玩什么》CPU 重建交付下载索引

本页汇总完整包、分包下载和完整性核验。

任务日期：2026-11-04。本页在压缩包封存后单独加入仓库，便于找回下载地址；它不改变压缩包内的实验、模型或 SHA256 清单。

## 完整工程与分包

优先下载完整工程包。也可以下载三个分包，解压到同一个父目录。三个分包互不重复，合并后的 3,245 个成员与完整包逐文件 SHA256 一致。

| 文件 | 字节数 | SHA256 | 下载 |
|---|---:|---|---|
| TogetherPlay_CPU_Rebuild_Complete.zip | 249791434 | `05dd3cabcbd641c02f89c6d232a5c2521b9c12d78c441a462c3f8f9c5d760f0b` | [下载完整包](https://chatgpt.com/library?file_id=libfile_0aa12d20278c8191bdd73a7149e165d9&account_id=personal) |
| TogetherPlay_CPU_01_Code_Reports.zip | 46899593 | `baa8fbd64a7fe93b07908ca5727128e42752877a95b288b2d6d4ae23414a01e0` | [下载代码与报告](https://chatgpt.com/library?file_id=libfile_52b89f3c1fb88191a4c3e4ee567be69c&account_id=personal) |
| TogetherPlay_CPU_02_Data.zip | 42013018 | `aced1808354081ac437cda1a894734ba528878ec533a3bad10f6eec3f3484939` | [下载数据](https://chatgpt.com/library?file_id=libfile_ea7d35ab01b48191b119e8d340736860&account_id=personal) |
| TogetherPlay_CPU_03_Models_Results.zip | 160878867 | `b8c2dc02828b6e6bb831cf2fd5e4fe84d0cebc7963721e85e5f7a0f6538d678c` | [下载模型与结果](https://chatgpt.com/library?file_id=libfile_5b4fcbbcef48819197b0d58133d9dfe3&account_id=personal) |

校验文件：[SHA256SUMS.txt](https://chatgpt.com/library?file_id=libfile_fdda225d95b8819183491377d491cbe0&account_id=personal)；[release_inventory.json](https://chatgpt.com/library?file_id=libfile_d052325a33108191a67802e4c4761044&account_id=personal)；[archive_integrity_verification.json](https://chatgpt.com/library?file_id=libfile_eb9192ff92608191a3a5fd566a0da061&account_id=personal)。

完整包的内部清单覆盖 3,243 个文件，另附两份清单文件。4 个外层 ZIP 的 CRC、外层 SHA256 和所有解压成员内容已实际读取核验，均为 PASS。

## 五份最终报告

下列 Markdown 版本已经提交本仓库并回读核验；相应 PDF 完整保存在压缩包内同名路径。五份 PDF 共 62 页，已全部完成视觉检查。单份 PDF 的独立保存请求返回 HTTP 403，未宣称其单独持久化成功；恢复 PDF 请使用上面的完整包或代码与报告分包。

| 报告 | 仓库中的 Markdown | ZIP 内的 PDF 路径 | 页数 |
|---|---|---|---:|
| 完整技术报告 | [TECHNICAL_REPORT_zh.md](reports/TECHNICAL_REPORT_zh.md) | `reports/TECHNICAL_REPORT_zh.pdf` | 28 |
| 历史复现对照 | [HISTORICAL_REPRODUCTION_zh.md](reports/HISTORICAL_REPRODUCTION_zh.md) | `reports/HISTORICAL_REPRODUCTION_zh.pdf` | 7 |
| 前沿创新验证 | [FRONTIER_VALIDATION_zh.md](reports/FRONTIER_VALIDATION_zh.md) | `reports/FRONTIER_VALIDATION_zh.pdf` | 10 |
| 工程复现手册 | [REPRODUCTION_GUIDE_zh.md](reports/REPRODUCTION_GUIDE_zh.md) | `reports/REPRODUCTION_GUIDE_zh.pdf` | 8 |
| 复现验收总报告 | [ACCEPTANCE_REPORT_zh.md](reports/ACCEPTANCE_REPORT_zh.md) | `reports/ACCEPTANCE_REPORT_zh.pdf` | 9 |

## 文献、适配与数据审计

- [本次15项文献比较矩阵](https://chatgpt.com/library?file_id=libfile_7ecc799125b4819188b865eff5217315&account_id=personal)。这是新整理的矩阵，不是未能找回的旧25项原件。
- [本次文献综述](https://chatgpt.com/library?file_id=libfile_16bf7307f4fc8191ac44a3912aff3143&account_id=personal)。
- [论文机制与项目适配说明](https://chatgpt.com/library?file_id=libfile_3b86a40999348191baf53bb2983308e0&account_id=personal)。
- [附件和真实数据审计](https://chatgpt.com/library?file_id=libfile_080665076aa481918ed97897a35277a8&account_id=personal)。

## 交付状态与恢复边界

- L1 数据恢复 PASS；L2 历史复现 PARTIAL；L3 前沿实现及公平实验 PASS；L4 工程恢复 PASS；L5 交付保存 PARTIAL。
- 所有本次实验均在 CPU 上执行。48 项公开测试通过；已实际完成全新目录恢复与一个冻结 TabM 配置的从初始化重训。第二遍完整调参未执行。
- 300 个小型源码、配置、Markdown 报告、审计和结果文件已逐文件从源码提交 `942396bc1e6061458c5715ad9ec6136d29814615` 回读一致，之后两个审计回执提交于 `13a22766045106965947cab39c4bd61d92cee670` 并回读一致。本页为后续下载导航。
- GitHub Releases 大型附件未上传，未完成 GitHub Releases 回下载核验。以上下载指向本次实际保存的文件，不等于大型资产已经存放在 GitHub Releases。
- 压缩包保存本次新研究的全部必要数据、权重、候选、预测、正式结果及审计。重做原始 03/04 历史检查点回放仍需要用户原附件中的历史大数据和权重；原 05 及旧前沿工程的缺失边界保留。
- V1 原始结果和恒定特征缺陷诊断、事后 guard 修复补充分别保存。guard 是固定模拟世界中的探索性补充，不替代原始冻结主分析，不代表真实 Steam 满意度增益。
- guard 因子化评分在部分规模上加快，但完整推荐流程没有取得加速；与 HGB 的主场景效用差异区间跨零。详见报告。
