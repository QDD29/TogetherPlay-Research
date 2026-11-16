"""Build source-backed readme, metric table, provenance and a portable code/results archive."""
import sys
sys.dont_write_bytecode=True
import csv
import hashlib
import json
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    gen=read(ROOT/'audits/generation.json');replay=read(ROOT/'audits/cache_replay.json')
    summary=read(ROOT/'results/summary.json');audit=read(ROOT/'audits/independent_report.json')
    assert gen['status']==summary['status']==audit['status']=='PASS'
    assert replay['teacher_metrics']['calls']==0
    assert gen['labels_sha256']==replay['labels_sha256']==summary['labels_sha256']==sha(ROOT/'labels/actions.jsonl')
    lines=[]
    for r in summary['variants']:
        for split,m in r['by_split'].items():
            dec=r['allocation']['by_split'][split]
            lines.append(dict(model=r['variant'],split=split,rmse=m['rmse'],mae=m['mae'],top1=m['context_macro_top1'],
                pairwise=m['context_macro_pairwise_accuracy'],milp_net_per_user=dec['milp']['mean_market_net_utility_per_user'],
                greedy_net_per_user=dec['greedy']['mean_market_net_utility_per_user']))
    with (ROOT/'results/comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(lines[0]));w.writeheader();w.writerows(lines)
    table='\n'.join(f"| {r['model']} | {r['split']} | {r['rmse']:.4f} | {r['top1']:.1%} | {r['milp_net_per_user']:.4f} |" for r in lines)
    tabm=next(r for r in summary['variants'] if r['variant']=='tabm8')
    readme=f'''# 一起玩什么 · 方案B本地实现

完成日期：2026-11-15。主线：LightGCN兴趣表示 → 固定Persona/情境 → LLM逐动作行为 → 确定性环境结算 → TabM净收益代理 → Greedy/MILP。

本版依据source/方案B.pdf完整13页实现N1–N5主链路，并加入成员数、记忆/Persona和排序损失消融。按用户要求，本地0.6B模型用于跑通链路，不以行为拟人质量作为当前完成标准。P-TabM与真人校准保留为后续研究，不假称已完成。

## 直接使用

按用户最新要求，演示页面工作已停止，不纳入本轮交付或验收。直接使用以下脚本与结果文件。

在本目录的PowerShell中：

```powershell
# 离线核验所有缓存：无需打开LM Studio，绝不会生成新标签
.\\Run-PlanB.ps1 -Stage replay
# 复用标签训练；已有完成的配置会跳过
.\\Run-PlanB.ps1 -Stage train
# 运行结构、环境和学生冒烟测试
.\\Run-PlanB.ps1 -Stage test
```

首次构建新版本数据才需要 `-Stage generate -AllowGenerate`。现有批次已经完整生成，重复执行会读取同配置缓存。不要改动当前冻结配置/快照来覆盖现有标签；更换教师时，在同工作区建立新实验目录，复制代码、配置与data，保留原目录的labels/cache/results不动，在新目录重新生成独立版本。

## 本次实际运行

- 40名匿名玩家、12款游戏；200个情境、1,200条动作标签，50个市场。
- train/validation/test_A/test_B =120/24/28/28；同情境所有动作一起划分，test_B好友留出。
- 复用本地Qwen3-0.6B Q8_0，LM Studio GPU全量卸载；seed17、temperature0、两轮上限。
- 完整批次累计教师调用 {gen['frozen_generation_cost']['calls']} 次，{gen['frozen_generation_cost']['tokens']:,} tokens（含结构修复，不含独立冒烟）。动作一次执行不等于单次HTTP请求。
- 离线重放1,200条结果一致，新增LLM调用0。
- 7组学生正式训练均为CUDA、seed17；TabM8评分器参数 {tabm['fit']['scorer_parameters_excludes_lightgcn']:,}，不包含LightGCN底座或教师权重。
- GPU吞吐测量见各模型metrics.json，预热/重复计时与包含预处理的总耗时分开记录，不能直接当线上端到端加速比。

## 实测对照

| 模型 | 留出集 | RMSE | 情境Top1 | MILP合成净效用/市场用户 |
|---|---|---:|---:|---:|
{table}

所有效用由同一冻结教师标签评价，不以学生预测充当实际收益。完整教师Oracle只针对已声明市场内的候选集，非所有Steam游戏与好友的全局最优。

## 技术实现与改进

1. **LightGCN保留**：只读原训练期32维用户/游戏向量；加上内容、Persona、时间与记忆构成167维事前特征。
2. **共享小模型角色切换**：一份Qwen权重轮流扮演接触到推荐的玩家，邀请方向和最多两轮协商由程序控制。
3. **双层内容寻址缓存**：角色请求与完整动作都有模型/提示词/配置/快照哈希及校验；失败、中断和修复可追溯。
4. **可审计环境结算**：拥有、好友、时段、角色和人数核验；五状态唯一结算；只对参与者计体验与外部选项，成本仅扣一次。
5. **轻量TabM代理**：独立TabM-style实现，保留BatchEnsemble参数共享与逐成员监督。比较MLP、K=1/8/16、记忆/Persona消融与回归+排序，不把分支当人格。
6. **优化闭环**：Greedy、MILP、个人/单侧策略与完整动作教师Oracle；约束和冻结收益独立复核。

## 模型与接口

当前配置 `configs/local.json`；接口实现 `planb/providers.py`，示例 `configs/providers.example.json`。LM Studio使用 `http://127.0.0.1:1234/v1`。

OpenAI与DeepSeek均预留Chat Completions适配器。将示例单个配置复制到新的JSON文件，填写实际兼容模型/部署版本，环境变量设置 `OPENAI_API_KEY` 或 `DEEPSEEK_API_KEY`，显式开启 `allow_cloud`；然后在新实验目录用 `run.py generate --config configs/你的配置.json --allow-generate`。密钥不写配置或缓存。OpenAI使用JSON Schema，DeepSeek使用JSON object并本地校验；云端接口未实测，具体模型的seed和解码参数支持须按官方能力配置。DeepSeek配置不发送seed，因此不能承诺远端逐字复现，缓存是冻结结果依据。

如需重新启动本机教师：

```powershell
lms load qwen3-0.6b --gpu max --context-length 4096 --parallel 1 --identifier togetherplay-qwen-0.6b -y
lms server start --bind 127.0.0.1 --port 1234
```

## 已知限制与未执行项

- 小模型存在动作同质化、理由与动作不一致、接受不可用时段等问题；本次1800个最终角色回应全部为accept，没有实际生成reject或counteroffer。五状态差异由环境对时间/参与资格等约束的结算产生，不能宣传教师已呈现丰富拒绝或协商行为。本次发现接受不可用时段 {gen['unavailable_accepts']} / {gen['accepted_response_count']} 次，由环境拒绝参与。详细原始响应和质量计数均保留。这是链路验证数据，不是高质量真人行为标注。
- E=0.5G+0.3A+0.2C、外部选项0.35和动作成本是未校准合成协议。标签是单次实现值，不是真实满意度或行为期望。
- 固定单种子；同世界市场Bootstrap不能解释为真人总体或LLM随机性置信区间。
- HGB未执行：遵守用户正式模型运行仅GPU要求。不能宣称胜过HGB。global_mean/action_mean仅为训练标签统计基线。
- rule_policy是同结算尺度的新透明规则行为对照，不冒充原概率模拟器；原模拟器跨世界绝对收益未直接对比。
- 未做人类标注校准、独立新Persona类型测试或P-TabM多情境监督，不将可选方向写为已验证成果。

## 文件与复核

`data/`冻结情境与特征；`labels/`完整动作与轨迹；`cache/teacher/teacher.sqlite3`持久缓存；`results/`训练、检查点、预测、排名和优化；`audits/`生成/重放/独立校验；`docs/`详细协议；`source/`原PDF与完整提取文本。

主复核结果在 `audits/independent_report.json`。旧项目目录与旧交付包未覆盖。本项目依赖工作区现有 `.togetherplay_env`、CUDA覆盖目录、原baseline数据/向量，以及D盘现有Qwen权重；压缩包不内嵌这些大型运行依赖。
'''
    (ROOT/'README.md').write_text(readme,encoding='utf-8')
    source={'source_pdf':sha(ROOT/'source/方案B.pdf'),'labels':sha(ROOT/'labels/actions.jsonl'),
            'date':'2026-11-15','seed':17,'status':'PASS','cache_replay_new_calls':0,'cuda_fits':7,
            'limitations':['tiny-model pipeline validation','single synthetic teacher world','cloud adapters reserved, not live tested']}
    (ROOT/'audits/completion.json').write_text(json.dumps(source,ensure_ascii=False,indent=2),encoding='utf-8')
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and not {'tmp','demo'}.intersection(p.relative_to(ROOT).parts) and p.name not in {'file_manifest.json','demo.md'})
    manifest=[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]
    (ROOT/'file_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=ROOT.parent/'TogetherPlay_PlanB_2026-11-15.zip'
    if archive.exists():raise FileExistsError('Preserve previous delivery archive')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in [*files,ROOT/'file_manifest.json']:z.write(p,(Path(ROOT.name)/p.relative_to(ROOT)).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n',encoding='ascii')
    print(json.dumps({'status':'PASS','archive':str(archive),'sha256':sha(archive),'files':len(files)+1},ensure_ascii=False))

if __name__=='__main__':main()
