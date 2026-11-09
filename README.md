# codebase-agent

用自然语言理解代码库：提问代码结构、查找函数、查看调用关系、评审 PR。
检索层把**向量检索 + BM25 + AST 符号名匹配**三路结果用 RRF 融合，建立在 tree-sitter
解析出的函数/类块之上；提供 **FastAPI Web UI** 与 **命令行** 两种入口。

> 应用代码位于 [`codebase-agent/`](./codebase-agent/)，安装与配置详见
> [子项目 README](./codebase-agent/README.md)。

## 功能

- **代码问答**：混合检索（RRF）+ 项目结构地图；答案引用文件可点击查看源码；长函数按块索引。
- **对话历史**：SQLite 持久化，侧边栏可折叠，支持多轮追问（历史带入模型）。
- **依赖图**：基于 vis-network 的四种视图（洋葱分层逐层展开 / 交互式 / 模块聚合 / 调用树）。
- **PR 分析**：在独立 git worktree 中检出 PR head，不改动共享克隆，输出中文报告 + AI 总结（改动 / 影响 / 风险）。
- **Python + Go**：tree-sitter 解析，按语言映射节点类型。
- **可观测与运维**：查询 trace、👍/👎 反馈、指标页与 Prometheus、限流、LLM 超时/重试/降级、
  成本估算与预算告警、备份/恢复、影子模式周报、CI 门禁。

## 快速开始

```bash
cd codebase-agent
cp .env.example .env          # 填入 LLM_API_KEY（可选 LLM_MODEL / LLM_BASE_URL）
run.cmd                       # Windows 一键启动（应用 + 隧道）
# 或手动：
python -m uvicorn web.main:app --host 127.0.0.1 --port 8000
```

打开 http://127.0.0.1:8000/ui/ ，输入一个 **Python 或 Go** 仓库地址，点击"分析"后即可提问。

## 目录结构

```
.
├── .github/workflows/ci.yml    # CI：编译 + 快速测试 + 检索冒烟门槛
├── codebase-agent/             # 应用
│   ├── agent/                  # ReAct 循环 + 检索编排
│   ├── code_parser/            # tree-sitter AST（Python/Go）+ 解析缓存
│   ├── retrieval/              # ChromaDB + BM25 + AST 索引 + RRF 融合
│   ├── embedding/              # 可配置向量模型
│   ├── cache/                  # Redis（可选）
│   ├── analysis/               # PR diff / 影响分析 / 中文报告
│   ├── web/                    # FastAPI + 静态前端
│   ├── evaluation/             # 评测脚本 + Q&A 数据集
│   ├── scripts/                # 备份 / 告警 / 周报
│   └── docs/ROADMAP.md         # 改进路线图
└── docs/                       # 设计文档
```

## 测试与评测

```bash
cd codebase-agent
pip install -e ".[dev]"
pytest -m "not slow"                                  # 快速测试（CI 使用）
python evaluation/benchmark.py fastapi --min-hit-rate 0.6   # 检索回归
python evaluation/ci_benchmark.py --min-hit-rate 0.8        # 离线冒烟
python scripts/weekly_review.py --days 7                    # 影子模式周报
```

## 文档

- [应用说明与配置](./codebase-agent/README.md)
- [改进路线图（Demo → 影子 → 灰度 → 生产）](./codebase-agent/docs/ROADMAP.md)