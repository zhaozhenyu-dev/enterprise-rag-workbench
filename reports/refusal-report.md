# 生成层拒答评测报告

生成时间：2026-12-17T16:37:30+08:00

| 指标 | 数值 |
|---|---:|
| 总题数 | 50 |
| 判断正确 | 50 |
| 无答案题数 | 10 |
| 正确拒答 | 10 |
| 可回答题数 | 40 |
| 可回答题被误拒 | 0 |
| 可回答题带引用 | 40 |

## 逐题结果

| ID | 期望拒答 | 实际拒答 | 正确 | 引用数 | 答案摘要 |
|---|---:|---:|---:|---:|---|
| rag-01 | False | False | True | 1 | RAG 的中文名称是“检索增强生成”[1]。 |
| rag-02 | False | False | True | 1 | RAG 的完整流程包括：解析与清洗、切分、向量化、检索和生成。文档入库时先建立可复用的索引，查询时只对问题编码并执行检索，再拼接上下文并生成回答。[1] |
| rag-03 | False | False | True | 2 | 让模型在回答中标注来源，答案即可回到原文核对 [1]。具体做法是：要求模型只依据检索资料回答并标注来源 [1]；引用编号只能指向本次检索结果，程序检查编号是否越 |
| rag-04 | False | False | True | 2 | 知识更新后不需要重新训练模型，是因为 RAG 系统在回答前先从私有知识库检索相关资料，再交给大模型生成答案；更新文档后只需重建检索索引，无需重新训练模型参数 [ |
| rag-05 | False | False | True | 1 | 当向量模型或外部 API 等外部依赖失败时，可采用主备降级设计，使服务退回到关键词检索，或至少展示命中的资料块，从而保证服务不中断 [1]。 |
| chunk-01 | False | False | True | 1 | chunk 太小会丢失上下文，块太大会引入噪声并增加 token 成本 [1]。 |
| chunk-02 | False | False | True | 1 | 配置了 overlap 不代表真实重叠：段落很短时，切分器可能直接按段落切开，实际重叠为 0，因此工程上要检查相邻块的真实后缀和前缀 [1]。 |
| chunk-03 | False | False | True | 1 | bge-small-zh-v1.5 输出 512 维向量。[1] |
| chunk-04 | False | False | True | 1 | FAISS 是向量索引库，不是模型。[1] |
| chunk-05 | False | False | True | 1 | 混合检索中，BM25 对精确术语更稳定，向量检索更擅长同义表达；融合时使用 RRF 根据排名融合多路结果，而不直接比较不同检索器的原始分数。[1] |
| eval-01 | False | False | True | 1 | 回答中的引用编号只能指向本次检索结果，程序需检查编号是否越界，并将编号映射回文档、标题和原文摘录。[1] |
| eval-02 | False | False | True | 1 | 资料没有答案时，系统应回答“资料中未提及”，而不是使用模型常识补写 [2]。 |
| eval-03 | False | False | True | 1 | Recall@k 衡量相关块是否被召回 [1]。 |
| eval-04 | False | False | True | 1 | MRR 关注第一个相关结果的位置，而不是命中数量 [1]。 |
| eval-05 | False | False | True | 1 | 只准备 10 道容易题不够，是因为这类题目可能饱和，无法比较不同检索方案 [1]。 |
| prompt-01 | False | False | True | 1 | System Prompt 规定模型角色、输出格式和边界，User Prompt 承载本次用户输入，两者职责不能混在一起。[1] |
| prompt-02 | False | False | True | 1 | temperature=0 的输出最稳定；temperature=1.0 更具创造性，但也更容易偏离格式。周报和 JSON 抽取通常选择较低温度。[1] |
| prompt-03 | False | False | True | 2 | 模型返回的 JSON 字符串应使用 `json.loads` 解析，不要使用 `eval`，因为 `eval` 会执行任意代码 [1]。解析后还需进行结构校验， |
| prompt-04 | False | False | True | 2 | 不能用 eval 解析模型输出，因为它会执行任意代码，存在安全风险；模型返回的 arguments 或 JSON 文本是字符串，应使用 json.loads 解 |
| prompt-05 | False | False | True | 3 | 资料中包含相关信息。Prompt 约束不能替代程序校验，程序还必须检查字段和类型，并在解析失败时重试或返回安全兜底 [1][2]。此外，模型返回的 argume |
| api-01 | False | False | True | 1 | DeepSeek 使用 OpenAI 兼容协议 [1]。 |
| api-02 | False | False | True | 1 | 401 表示认证失败，应检查 API Key；429 表示限流，应退避重试。[1] |
| api-03 | False | False | True | 1 | 接口限流（429）时应退避重试，并使用指数退避控制重试次数；同时请求应设置 timeout，写操作若可能重复执行还需考虑幂等性 [2]。 |
| api-04 | False | False | True | 1 | 模型响应的 usage 通常包含 prompt_tokens、completion_tokens 和 total_tokens [1]。 |
| api-05 | False | False | True | 2 | API Key 应通过环境变量或 Secrets 注入/读取，不能写死在代码里，也不能提交到 Git 或写入镜像 [1][3]。 |
| agent-01 | False | False | True | 2 | Function Calling 的 arguments 是 JSON 字符串，程序需要解析并校验后才执行真实函数 [1][4]。 |
| agent-02 | False | False | True | 1 | tool_call_id 用于把调用请求和工具结果配对；同一轮调用多个工具时，缺少正确编号会让模型无法判断结果归属。[1] |
| agent-03 | False | False | True | 1 | ReAct 循环包括判断、行动、观察、再判断这几个步骤 [1]。 |
| agent-04 | False | False | True | 3 | 防止 Agent 一直重复调用工具，关键是给 ReAct 循环设置最大轮数限制，避免重复调用工具或陷入无限循环 [1]。此外，工具执行前应校验参数和工具白名单  |
| agent-05 | False | False | True | 1 | 评分模型的三个权重分别是：技能 0.6、经验 0.25、学历 0.15 [1]。 |
| backend-01 | False | False | True | 1 | FastAPI 用于暴露健康检查、文档入库和问答接口 [1]。 |
| backend-02 | False | False | True | 1 | 为了追踪一次请求，日志中应记录 request_id，以及检索耗时、生成耗时、模型用量和错误类型；同时日志不能记录明文密钥。[1] |
| backend-03 | False | False | True | 1 | 测试外部 LLM 时应使用 unittest.mock 替换网络请求 [1]。 |
| backend-04 | False | False | True | 2 | docker build 成功只说明镜像能够构建，并不证明应用真的能运行；更严格的 CI 需要启动容器并访问健康接口，才能验证应用可用 [1][2]。 |
| backend-05 | False | False | True | 1 | 开发、测试和生产环境应使用不同配置；API Key 和模型地址通过环境变量或 Secrets 注入，不写死在代码里。[1] |
| security-01 | False | False | True | 1 | 企业系统权限遵循**最小权限原则**：员工只获得岗位需要的菜单、数据和操作权限，管理员账号与日常账号分离。[1] |
| security-02 | False | False | True | 1 | 员工离职或转岗时，应及时停用账号并回收权限 [1]。 |
| security-03 | False | False | True | 1 | Prompt Injection 可能诱导模型忽略规则 [2]。因此工具调用必须使用白名单、参数校验和高风险操作人工确认 [2]。 |
| security-04 | False | False | True | 2 | 限制模型可调用工具的核心手段是使用**工具白名单**，并在执行前进行**参数校验** [2][3]。此外，高风险操作还需**人工确认** [3]。 |
| security-05 | False | False | True | 1 | 3-2-1 备份原则是指：至少三份副本、两种介质、一份离线或异地 [1]。 |
| refuse-01 | True | True | True | 0 | 资料中未提及。 |
| refuse-02 | True | True | True | 0 | 资料中未提及。 |
| refuse-03 | True | True | True | 0 | 资料中未提及。 |
| refuse-04 | True | True | True | 0 | 资料中未提及。 |
| refuse-05 | True | True | True | 0 | 资料中未提及。 |
| refuse-06 | True | True | True | 0 | 资料中未提及。 |
| refuse-07 | True | True | True | 0 | 资料中未提及。 |
| refuse-08 | True | True | True | 0 | 资料中未提及。 |
| refuse-09 | True | True | True | 0 | 资料中未提及。 |
| refuse-10 | True | True | True | 0 | 资料中未提及。 |
