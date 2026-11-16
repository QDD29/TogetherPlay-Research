# 2026-11-16 实验交付索引

本分支保留仓库 main 原有资料，新增本轮好友情境属性方案与历史研究材料。没有上传 API key、DPAPI 加密凭据、环境变量文件或 Python/CUDA 环境。

## 本轮完整实验

- [实现与运行说明](togetherplay_plan_b_social_2026-11-16/README.md)
- [主结果汇总](togetherplay_plan_b_social_2026-11-16/reports/主结果汇总.md)
- [官方模式核验主对照](togetherplay_plan_b_social_2026-11-16/reports/openai_verified/结论与建议.md)
- [实验日志](togetherplay_plan_b_social_2026-11-16/WORKLOG.md)
- [最终校验记录](togetherplay_plan_b_social_2026-11-16/audits/completion.json)
- [完整实验 ZIP](archives/TogetherPlay_PlanB_Social_2026-11-16.zip)（约 63 MB，包含完整数据、反馈缓存、标签、模型、结果和代码）
- [ZIP SHA256](archives/TogetherPlay_PlanB_Social_2026-11-16.zip.sha256)

为方便直接浏览，代码、配置、报告、审计、画像及情境、模型权重/训练记录另外展开存放。较大的 SQLite 与逐情境标签、训练数据集保存在完整 ZIP 内，解压即可恢复本轮实验目录。模型正式训练使用 GPU、seed17；Luna medium 反馈缓存只生成一次，后续复用。

主要结果：生成 1,080 情境，官方模式核验后主集 696 条；2,342 次成功 Luna medium 请求，已知 5,003,762 token；两套正式对照共 12 个 GPU 模型。完整编辑器 Top-1 67.6%，拼接 TabM 73.5%。未参与召回为 0 等局限也完整保留，未只上传有利结果。

## 历史资料

`history/` 包含原始 Plan B、Active P-TabM、Luna medium 版本的代码、配置、说明、审计与报告，以及此前前沿技术调研、社交属性和替代框架研究。历史原始大数据、全部缓存和旧版 ZIP 未重复上传，本轮完整 ZIP 仅对应 2026-11-16 版本；本地旧版保持原样。

## 完整性与凭据排除

- [本轮文件清单及 SHA256](manifests/social_2026-11-16_files.json)
- [凭据扫描记录](manifests/social_2026-11-16_secret_scan.json)
- `.gitignore` 排除真实凭据、DPAPI 文件、`.env`、私钥及临时目录。

代码中的 `OPENAI_API_KEY`、`DEEPSEEK_API_KEY` 是环境变量名称，不是密钥值。`Run-SocialB.ps1` 引用的加密凭据路径不含实际凭据文件；部署时应自行在本地配置。缓存中的公开游戏资料、派生玩家特征和模拟反馈属于用户授权上传的实验资料。

GitHub 不会自动提供本机的 Python/CUDA 环境。完整 ZIP 用于恢复材料；运行依赖和本机路径约定见项目 README。旧代码保留原样用于溯源，并非所有历史版本都能在任意机器上开箱运行。
