# DeepSeek API 接入

## 兼容协议

DeepSeek 使用 OpenAI 兼容协议。代码通常只需要设置 base_url、api_key 和模型名，就能复用 Chat Completions 风格的消息结构。

## 常见错误

401 表示认证失败，应检查 API Key；429 表示限流，应退避重试。400 通常是请求格式或参数错误，不能无限重试。

## 超时与重试

请求应设置 timeout，并使用指数退避控制重试次数。写操作如果可能重复执行，还要考虑幂等性。

## token 与成本

模型响应的 usage 通常包含 prompt_tokens、completion_tokens 和 total_tokens。上下文越长，prompt token 和调用成本通常越高。

## 密钥安全

API Key 应从环境变量或 Secrets 读取，不能写死代码、提交到 Git 或写入镜像。
