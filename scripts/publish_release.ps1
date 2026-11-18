# 上传实验归档到私有GitHub Release（需要本机已安装GitHub CLI gh）
# 例：powershell -ExecutionPolicy Bypass -File scripts/publish_release.ps1 -Directory "D:\TogetherPlay_Archives"
param(
  [string]$Directory = ".",
  [string]$Repo = "QDD29/TogetherPlay-Research",
  [string]$Tag = "archive-2026-11-03"
)

$ErrorActionPreference = "Stop"
$expected = [ordered]@{
  "TogetherPlay_00_Reports_and_Code_Index.zip" = "c087548033efab6223bbcae7fada58420dcc4fb59b546f0f9a94381630eb4993"
  "TogetherPlay_01_Raw_Steam_and_Provenance.zip" = "842725f10019da6d70fa7cccb14ea1935b96626f3fe0a41ad469f2e2c3caa5ae"
  "TogetherPlay_02_Dense_Friends_Dataset.zip" = "8ff61197784c37cf64358bef604e302ae4bf174b414fcb310449b78d30cc6493"
  "TogetherPlay_03_Backbone_Experiments.zip" = "974989ef579c5b924532147bb3f119e9bddcdca72a6e74536de8c6a589de6ea8"
  "TogetherPlay_04_Early_Joint_Prototype.zip" = "22a08f71b0b3966a4b92b56bfdfdb7fb65c83244545330631ee3278e14082c43"
  "TogetherPlay_05_Later_Experiment_Records.zip" = "8df56c7fd0183c1f2e77ef1b002fb3c3bfe2cf19f247df9eede94f02c54a67bf"
  "TogetherPlay_Existing_Reports_2026-11-03.pdf" = "366888479d1cfb8cb038f5affb569e06092bab931744e7fadb5786f960113746"
}

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
  throw "未安装GitHub CLI： https://cli.github.com/"
}
& gh auth status 1>$null 2>$null
if ($LASTEXITCODE -ne 0) { throw "尚未登录GitHub CLI，请先运行 gh auth login" }

$visibility = (& gh repo view $Repo --json visibility --jq '.visibility')
if ($LASTEXITCODE -ne 0) { throw "GitHub仓库无法访问：$Repo" }
if ($visibility.Trim().ToUpperInvariant() -ne "PRIVATE") {
  throw "安全保护：仓库不是私有仓库，停止上传。"
}

$files = @()
foreach ($entry in $expected.GetEnumerator()) {
  $path = Join-Path (Resolve-Path $Directory) $entry.Key
  if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
    throw "缺少文件：$path；请先将7个文件放在同一目录。"
  }
  $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()
  if ($actual -ne $entry.Value) {
    throw "SHA256不匹配：$($entry.Key)；拒绝上传可能损坏的文件。"
  }
  $files += $path
  Write-Host "校验通过：$($entry.Key)"
}

& gh release view $Tag --repo $Repo 1>$null 2>$null
if ($LASTEXITCODE -ne 0) {
  & gh release create $Tag --repo $Repo --title "TogetherPlay Research - 2026-11-03" --notes "历史研究分类归档；详细内容、缺失范围及SHA256见仓库README。" --draft
  if ($LASTEXITCODE -ne 0) { throw "创建Release失败" }
}

& gh release upload $Tag @files --repo $Repo --clobber
if ($LASTEXITCODE -ne 0) { throw "上传Release附件失败" }

$release = (& gh release view $Tag --repo $Repo --json assets | ConvertFrom-Json)
if ($LASTEXITCODE -ne 0) { throw "无法验证Release附件" }
$remoteNames = @($release.assets | ForEach-Object { $_.name })
foreach ($name in $expected.Keys) {
  if ($remoteNames -notcontains $name) { throw "远端缺少附件：$name" }
}
Write-Host "已在GitHub检查到全部7个附件。"
Write-Host "Release仍是草稿；请在网页检查后决定是否发布。"

# 检查并发布 ZIP 文件
