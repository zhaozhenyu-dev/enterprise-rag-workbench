# Enterprise RAG Workbench

面向企业知识库的 RAG 工程项目，目标不是再做一个页面 Demo，而是覆盖文档入库、切分、持久化向量索引、混合检索、引用校验、评测、API 和工程测试。

在线 Demo：<https://zhaozhenyu-rag.streamlit.app>

> 首次打开时，Streamlit Cloud 需要安装依赖并下载 `bge-small-zh-v1.5` 模型，可能需要等待几十秒。点击“加载示例文档”后即可直接提问。

## 当前里程碑

已完成第一版核心链路：

- 文档入库并保存原始文档
- 句边界切分与真实 overlap
- FastEmbed `bge-small-zh-v1.5` 语义向量
- FAISS 持久化索引，查询时不再重建
- BM25 关键词检索
- 向量检索 + BM25 的 RRF 混合召回
- `[编号]` 引用提取及来源映射
- FastAPI `/documents`、`/query`、`/health` 接口
- Recall@k、MRR、Hit 指标及引用有效性检查
- Mock 外部模型的自动化测试
- 50 题评测集：8 篇知识文档、40 道可回答题、10 道无答案题

## 架构

```text
文档上传
  -> 文档清洗
  -> 句边界切分 + overlap
  -> FastEmbed 语义向量
  -> FAISS 持久化索引

用户问题
  -> 向量检索
  -> BM25 关键词检索
  -> RRF 混合排序
  -> Top-k 上下文
  -> DeepSeek 生成
  -> [编号] 引用校验
```

## 目录

```text
src/rag_workbench/
  models.py          文档、块、引用与回答数据结构
  chunking.py        切分与真实 overlap
  embeddings.py      FastEmbed 和测试用 HashingEmbedder
  vector_store.py    FAISS 持久化向量库
  lexical.py         BM25 关键词检索
  retrieval.py       向量 + BM25 的 RRF 混合检索
  citations.py       引用解析和来源映射
  generation.py      OpenAI 兼容模型客户端
  service.py         RAG 查询编排
  knowledge_base.py  文档存储与索引生命周期
  evaluation.py      检索与引用指标
  api.py             FastAPI 接口
```

## 运行测试

```bash
cd enterprise-rag-workbench
PYTHONPATH=src python3 -m pytest
```

当前测试覆盖切分重叠、向量持久化、BM25、混合检索、引用校验、接口与评测函数。

当前测试结果：**18 passed**。

## 运行评测

```bash
PYTHONPATH=src FASTEMBED_CACHE=/path/to/cache python3 scripts/run_eval.py
```

报告位于 `reports/eval-report.md` 与 `reports/eval-report.json`。当前基线在 40 道可回答题上：BM25 Hit@1 为 0.875，Vector 为 0.700，等权 Hybrid RRF 为 0.800。该结果说明当前题库偏术语匹配，后续应在验证集上调整融合权重，并用更困难的改写题复测。

### 验证集调参与留出集

`scripts/tune_hybrid.py` 将 40 道可回答题按类别拆成 21 道验证题和 19 道留出题，只使用验证集选择 RRF 权重。最终选中 `vector_weight=0.1、lexical_weight=1.0`，在留出集上 Hit@5=1.0、Recall@5=1.0、MRR@5=0.9035，与纯 BM25 基线持平。结果说明当前语料和题目偏关键词匹配；下一步需要增加更困难的同义改写题，再验证语义向量的真实增益。

### 生成层拒答评测

```bash
export DEEPSEEK_API_KEY=sk-xxx
PYTHONPATH=src python3 scripts/run_refusal_eval.py --scope unanswerable
```

该命令会真实调用模型逐题检查 10 道无答案题，报告输出到 `reports/refusal-report.md` 和 `reports/refusal-report.json`。使用 `--scope all` 会同时评估 40 道可回答题是否被误拒。

真实运行 50 题的结果：40 道可回答题全部作答且全部带引用、误拒 **0/40**；10 道无答案题全部回答“资料中未提及”，正确拒答 **10/10**；总计判断正确 **50/50**。

拒答判定只把“简短且没有引用的纯拒答”视为拒答，避免把“资料没有答案时应回答资料中未提及 [2]”这种正常答案误判为拒答。

## 启动演示页面

```bash
cd enterprise-rag-workbench
PYTHONPATH=src streamlit run streamlit_app.py
```

如需本地离线加载 bge 模型：

```bash
export FASTEMBED_CACHE=/path/to/fastembed_cache
```

## 接口

```text
GET  /health
GET  /documents
POST /documents
POST /query
```

`/query` 返回：

```json
{
  "answer": "RAG 会标注引用来源。[1]",
  "citations": [],
  "contexts": [],
  "refused": false,
  "trace_id": "abc123",
  "timings_ms": {}
}
```

## 启动 API

```bash
export DEEPSEEK_API_KEY=sk-xxx
uvicorn rag_workbench.server:app --host 0.0.0.0 --port 8000
```

如果本地已有模型缓存，可以设置 `FASTEMBED_CACHE`。部署到 Streamlit Community Cloud 时，入口文件为 `streamlit_app.py`，依赖由根目录的 `requirements.txt` 安装，并在 Secrets 中配置：

```toml
DEEPSEEK_API_KEY = "你的 DeepSeek Key"
```

不要把真实 Key 提交到仓库。第一次在线启动时 FastEmbed 会下载 `bge-small-zh-v1.5` 模型。

## 容器与持续集成

GitHub Actions CI 会执行两件事：

1. 安装依赖并运行全部 pytest 测试。
2. 构建 Docker 镜像，启动 API 容器，轮询 `/health` 确认服务真正可用，再清理容器。

本地构建与运行：

```bash
docker build -t enterprise-rag-workbench .
docker run --rm -p 8000:8000 \
  -e RAG_DATA_DIR=/tmp/rag-data \
  enterprise-rag-workbench
curl http://127.0.0.1:8000/health
```

## 已知限制与后续方向

1. 当前评测题库偏关键词匹配，混合检索尚未显著优于 BM25；下一步加入同义改写题，验证语义向量的真实增益。
2. 增加 PDF/Word 文档解析、文档删除和增量更新。
3. 补充结构化日志、指标监控和更细粒度的权限控制。
