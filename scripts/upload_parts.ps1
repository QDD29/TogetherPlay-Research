# Upload 34 TogetherPlay ZIP shards to a private GitHub Release, then run reconstruction.
# Example:
# powershell -ExecutionPolicy Bypass -File scripts/upload_parts.ps1 -PartsDir "D:\downloads\TogetherPlay_parts"
param(
  [string]$PartsDir = ".",
  [string]$Repo = "QDD29/TogetherPlay-Research",
  [string]$Tag = "upload-parts-2026-11-03",
  [switch]$SkipWorkflow
)

$ErrorActionPreference = "Stop"
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
  throw "GitHub CLI not installed. See https://cli.github.com/ and run gh auth login."
}
$base = (Resolve-Path -LiteralPath $PartsDir).Path
$groups = [ordered]@{ "01" = 9; "02" = 7; "03" = 12; "04" = 6 }
$files = @()
foreach ($group in $groups.Keys) {
  $n = $groups[$group]
  for ($i = 1; $i -le $n; $i++) {
    $filename = "TP{0}_{1:D2}_of_{2:D2}.zip" -f $group, $i, $n
    $file = Join-Path $base $filename
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
      throw "Missing shard: $filename"
    }
    $size = (Get-Item -LiteralPath $file).Length
    if ($size -lt 100 -or $size -gt 25MB) {
      throw "Unexpected shard size: $filename ($size bytes)"
    }
    $files += $file
  }
}

& gh auth status 1>$null 2>$null
if ($LASTEXITCODE -ne 0) { throw "gh is not authenticated. Run gh auth login." }
$visibility = & gh repo view $Repo --json visibility --jq '.visibility'
if ($LASTEXITCODE -ne 0 -or $visibility.Trim().ToUpperInvariant() -ne "PRIVATE") {
  throw "Refusing upload: target repository is not verified private."
}

& gh release view $Tag --repo $Repo 1>$null 2>$null
if ($LASTEXITCODE -ne 0) {
  & gh release create $Tag --repo $Repo --draft --title "TogetherPlay temporary shards" --notes "Temporary shards; originals are reconstructed and verified by GitHub Actions."
  if ($LASTEXITCODE -ne 0) { throw "Failed to create private draft Release." }
}

Write-Host "Uploading $($files.Count) shards to $Repo / $Tag"
& gh release upload $Tag @files --repo $Repo --clobber
if ($LASTEXITCODE -ne 0) { throw "Upload failed. Rerun after addressing the problem; --clobber replaces matching names." }

Write-Host "All shards have been uploaded to the Release."
if (-not $SkipWorkflow) {
  & gh workflow run reassemble-togetherplay.yml --repo $Repo --ref main --field "release_tag=$Tag" --field "groups=01,02,03,04"
  if ($LASTEXITCODE -ne 0) {
    throw "Shards uploaded; workflow dispatch failed. Start it manually in the repository Actions tab."
  }
  Write-Host "Workflow dispatched. View the run in GitHub Actions and check the reconstructed ZIPs in Releases."
}

# 上传拆开的 ZIP 文件
