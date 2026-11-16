# 冻结 LLM 教师：生成一次，训练重复读缓存

实现完整读取 `source/方案B.txt` 的逐动作协议。一个共享模型依次扮演接触到推荐的玩家，固定 `seed=17, temperature=0, top_p=1`，最多两轮；每动作是一条完整交互轨迹，不是一次语言模型请求，也不做 Monte Carlo 重采样。

```python
from planb.teacher import CachedTeacher
config = {
    "provider": "lmstudio",
    "model": "togetherplay-qwen-0.6b",
    "base_url": "http://127.0.0.1:1234/v1",
    "weights_sha256": "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    "quantization": "Q8_0",
    "backend_version": "填写实际 LM Studio 版本",
    "environment_version": "planb-env-v1",
    "cache_only": False,  # 仅首次明确生成时使用；默认 True
    "max_tokens": 256,
    "response_format": "json_schema",
    "max_repairs": 1,
}
teacher = CachedTeacher(config, "artifacts/teacher_cache")
trace = teacher.simulate(context, "invite_u")
assert trace["status"] == "valid"  # invalid 不可送去结算/训练
result = environment.settle(context, "invite_u", trace["final_decisions"])
config["cache_only"] = True
replay = CachedTeacher(config, "artifacts/teacher_cache")
assert trace == replay.simulate(context, "invite_u")
assert replay.calls == 0
```

输入 `context`：`context_id`，`personas={u:卡片,v:卡片}`，`pre_memory={u:私有记忆,v:私有记忆}`，`game`，`rules={slots:[0,1,2], difficulties:[easy,normal], roles:[support,lead,flexible],...}`。完整快照参与哈希；提示只给当前角色的卡片、私有记忆、游戏、合法选择与已经公开的回应。不得将学生预测或后验信息放进快照。

输出 `trace.status` 是 `valid` 或 `invalid`；`final_decisions` 的每项是 `{role,decision,slot,difficulty,role_choice,preference_satisfaction,reason}`。只允许 `accept/reject/counteroffer`；教师不生成资格、五状态或 Y。JSON 校验失败最多修复一次（可配 0–2 次），原始输出、失败原因、重试、token、延迟都记录；仍失败整条动作无效，不制造替代标签。`rounds` 是按时间排序的角色调用事件列表，每项带 1/2 的轮号，不是每轮一个容器。

动作：`none` 无调用；`personal` 只接触 u；`invite_u/invite_v` 必须先询问发起人，发起人拒绝则不接触受邀人；发起人的 counteroffer 可作为邀请条件发出。`independent` 分别询问两人，互不泄露回应；`linked` 顺序询问两人，可看到之前已公开回应。出现 counteroffer 才进入第二轮；关联活动中任一方明确拒绝便结束协商。第二轮仍 counteroffer 的角色不算接受，交由环境处理；双方最终条件是否匹配也由环境判断。

`teacher.sqlite3` 保存逐请求和完整动作两层缓存。SHA-256 覆盖快照、动作、提示原文/版本、结构化 schema、provider、model、权重哈希、量化、后端版本、端点、解码配置和环境版本。每条记录有独立内容 checksum；发现损坏报错，绝不偷偷再生成。SQLite FULL 同步与事务保证提交原子性，完成的请求可恢复缺失的动作轨迹。已发出但未落盘的请求处于 `started`，抛 `UncertainCallError`，因为断电后无法证明服务端未完成，不自动重采样。网络/HTTP 错误抛 `ProviderError` 并冻结失败记录，与模型 JSON 不合规严格区分。不要删除失败条目来伪装同一版本的“首次”结果；修复配置或明确新实验版本再生成。

`trace.calls/tokens/seconds` 是冻结轨迹原始生成成本，重放逐字保持相同；`teacher.metrics` 是本进程实际新请求数、token、耗时与缓存命中数，训练时应为 0 次新请求。`cache_only`、timeout、密钥环境变量和 cloud 开关不改变教师身份，密钥不写缓存或日志。不要把密钥放在 base_url 或 extra_body；API key 仅通过环境变量读取。

本地适配器只允许 loopback 地址，使用标准库 urllib；不自动切云端、不自动重试网络错误。配置模板保留 OpenAI/DeepSeek，但 `allow_cloud=false` 且 `cache_only=true`；本轮没有云模型调用。DeepSeek 适配器使用 JSON object，不发送不支持的 seed：17 仍是实验种子，无法称其为服务端采样种子。OpenAI 模型需明确支持 Chat Completions temperature/seed 和 JSON Schema；不兼容会失败，不会静默改变参数。远端权重不可验明时 `weights_sha256` 应写明确的固定部署版本，并在报告说明并非实测权重哈希。

Qwen 小模型提示使用 `/no_think`，若本地后端支持可附 `extra_body={"chat_template_kwargs":{"enable_thinking":false}}`，该设置也参与缓存指纹。温度 0 和固定 seed 不保证跨硬件逐字复现，精确复用依靠已冻结的缓存。0.6B 模型只用于轻量原型，行为有效性需要单独检查。

离线测试：`python -m unittest discover -s tests -p test_teacher.py -v`。Mock 仅用于测试，不是生产标签后备；覆盖零调用精确重放、缓存损坏、schema 修复/失败、模型版本隔离、邀请顺序、隐私、最多两轮、断点恢复与网络错误。

接口参考（2026-11-15 查阅）：[LM Studio JSON Schema](https://lmstudio.ai/docs/developer/openai-compat/structured-output)、[DeepSeek JSON Output](https://api-docs.deepseek.com/guides/json_mode/)、[OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)。
