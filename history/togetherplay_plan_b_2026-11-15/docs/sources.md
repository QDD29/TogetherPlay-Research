# 实现资料与来源

方案依据：source/方案B.pdf（用户提供，2026-11-11版本B，13页）。已全文提取并核对架构、五状态、公式、训练目标、Oracle及验收边界。原本建议7B–8B，按用户最新指示改用本地0.6B进行链路验证。

2026-11-15核对的官方接口资料：

- LM Studio结构化输出：https://lmstudio.ai/docs/developer/openai-compat/structured-output 。Chat Completions携带JSON Schema；本地模型结构化回应仍由项目二次校验。
- Qwen官方GGUF：https://huggingface.co/Qwen/Qwen3-0.6B-GGUF 。本次实际复用本机Q8_0权重，没有重新下载。
- DeepSeek Chat Completions：https://api-docs.deepseek.com/api/create-chat-completion/ 。预留OpenAI兼容HTTP适配。
- DeepSeek JSON模式：https://api-docs.deepseek.com/guides/json_mode/ 。通过JSON object输出并本地严格校验，不把JSON合法等同语义可信。
- TabM论文：https://arxiv.org/abs/2410.24210 ，官方实现：https://github.com/yandex-research/tabm 。本工程复用项目原有BatchEnsemble改写实现，不声称复现官方基准。

源码复用：旧baseline的Dataset适配器、训练期LightGCN导出与TabM-style基础层。旧LLM/规则模拟器的后验收益和隐藏状态没有进入新版输入。源数据哈希见data/metadata.json。

OpenAI/DeepSeek接口仅预留，未发起云端请求；具体模型的解码能力由配置明确控制。官方接口说明仅支持实现兼容性，不支持任何实验效果主张。
