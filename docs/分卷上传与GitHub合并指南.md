# 在私有GitHub仓库上传分卷并自动合并：操作指南

> **实际状态（2026-11-04）**：已提交上传脚本、GitHub Actions工作流和校验代码；**尚未把大文件分卷上传至GitHub，也未执行远端合并**。当前环境无法直接连接GitHub传输ZIP字节，GitHub连接器又不提供Release二进制附件上传，因此仍需要在能访问文件的本机执行一次上传。拆分不能绕过这个环境限制。

## 分卷与结果

| 类别 | 本地分卷名 | 个数 | 还原ZIP |
|---|---|---:|---|
| 01 | TP01_01_of_09.zip ... TP01_09_of_09.zip | 9 | TogetherPlay_01_Raw_Steam_and_Provenance.zip |
| 02 | TP02_01_of_07.zip ... TP02_07_of_07.zip | 7 | TogetherPlay_02_Dense_Friends_Dataset.zip |
| 03 | TP03_01_of_12.zip ... TP03_12_of_12.zip | 12 | TogetherPlay_03_Backbone_Experiments.zip |
| 04 | TP04_01_of_06.zip ... TP04_06_of_06.zip | 6 | TogetherPlay_04_Early_Joint_Prototype.zip |

共34个分卷，每份最大约20 MiB。每个分卷本身是一个ZIP，里面恰有一个 `原文件名.zip.partNNN`，**不能在合并前手工更名或反复解压**。分卷中所有有效负载已在当前工作区按顺序完整重新计算SHA256，4组全部匹配原始ZIP。

## 方案A：有Windows和GitHub CLI时，只运行一个脚本

1. 把全部34个小ZIP下载到同一个本地目录，如 `D:\TogetherPlay_parts`。可以使用此前ChatGPT消息的20MiB分卷链接。**如果文件没有成功下载到本机，脚本就无法代你上传。**
2. 下载或克隆本私有仓库，并安装 [GitHub CLI](https://cli.github.com/)，在PowerShell运行 `gh auth login`，按官方提示在浏览器登录；不要向聊天窗口提供访问令牌。
3. 在本仓库根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\upload_parts.ps1 -PartsDir "D:\TogetherPlay_parts"
```

脚本先确认仓库为Private并检查34个文件名、数量和基本大小，再创建 `upload-parts-2026-11-03` Release草稿、上传分卷并触发GitHub Actions自动合并。

4. 进入 [Actions](https://github.com/QDD29/TogetherPlay-Research/actions) 查看 `Reassemble TogetherPlay ZIP parts`。检查成功后，在 [Releases](https://github.com/QDD29/TogetherPlay-Research/releases) 的草稿内查看原始的四个完整ZIP。

## 方案B：不用CLI，手动上传并点击合并

1. 进入仓库 `Releases → Draft a new release`；新建标签 `upload-parts-2026-11-03`，保存为 **Draft**。
2. 将34个分卷附件拖入该Release草稿。可以分批上传，但**必须上传所选类别的全部分卷**才能合并该类别。
3. 在 `Actions → Reassemble TogetherPlay ZIP parts → Run workflow` 填写 `release_tag=upload-parts-2026-11-03`，`groups=01,02,03,04`。
4. 等到工作流成功后查看同一个Release草稿中的四个完整ZIP。确认后可根据需要删除分卷附件，避免双份占用。

GitHub Actions使用标准库流式解压分卷，校验每个分卷内部成员名、合并后的大小、原始SHA256及最终ZIP CRC；失败会停止，不把错误文件当作成功上传。

## 重要限制

- **当前状态不是“已经将实验包上传到GitHub”**。必须以Release实际出现附件、工作流执行成功和SHA256核验通过作为完成证据。
- GitHub Actions不能直接读取ChatGPT临时的 `sandbox:/mnt/data/...` 路径。只有本机或能够获取文件的工具成功上传分卷后，GitHub才能合并。
- 这里交付的是原来01—04四个分类档案，不是已找不到的最新前沿实验完整版；不要把旧原型冒充TabM完整实验。
- 上传前保持仓库为Private，核查第三方数据来源许可；千万不要公开用户资料或账号凭据。
- 若只拿到了一个类别的分卷，可以先手动启动工作流并将 `groups` 改为 `01`、`02`、`03` 或 `04`，完成单包合并。
