# Prompt 与结构化输出

## 消息角色

System Prompt 规定模型角色、输出格式和边界，User Prompt 承载本次用户输入。两者职责不能混在一起。

## temperature

temperature=0 的输出最稳定；temperature=1.0 更具创造性但也更容易偏离格式。周报和 JSON 抽取通常选择较低温度。

## JSON 解析

模型返回的 arguments 或 JSON 文本是字符串，程序需要使用 json.loads 解析。不要使用 eval，因为它会执行任意代码。

## 结构校验

Prompt 约束不能替代程序校验。程序还必须检查字段和类型，并在解析失败时重试或返回安全兜底。
