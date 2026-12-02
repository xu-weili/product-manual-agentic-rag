# 产品手册知识助手 · Agentic RAG

面向产品安装、配置与故障排查，支持上传手册、按型号问答、来源引用和多轮追问。

Python · LangGraph · LangChain · Qdrant · Gradio · ONNX Runtime · RAGAS

## 功能

- **文档管理**：PDF、Markdown 上传、处理进度、单份删除与清空。
- **检索问答**：父子块索引、向量与中文 BM25 混合召回、RRF 融合、本地 BGE 重排序及按需补检。
- **多轮对话**：任务拆分、指代消解、型号切换与交互澄清，回答附来源。

## 功能演示

问答截图沿用同一会话的既有实测记录。

**文档管理**

![上传入口、知识库列表与单份文档删除](assets/01-document-management.png)

**带来源问答**

![根据安装手册回答电源指示灯问题](assets/02-answer-with-sources.png)

**连续追问**

先问供电检查，再用“它”追问 RPS 指示灯。

![连续追问与手册来源](assets/03-multi-turn-follow-up.png)

**型号切换**

![切换到 TL-R478G+ 后的配置回答和来源](assets/04-model-switch.png)

## 本地运行

需要 **Python 3.11**、Ollama，以及支持工具调用和结构化输出的 OpenAI 兼容 API。建议使用独立环境，在仓库根目录的 Windows PowerShell 中执行：

```powershell
python -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath 'project/.env')) {
    Copy-Item -LiteralPath 'project/.env.example' -Destination 'project/.env'
}
```

在本机的 `project/.env` 填写 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `MODEL_NAME`。启动 Ollama 后，准备模型并运行：

```powershell
ollama pull batiai/qwen3-embedding:0.6b
python project/scripts/prepare_reranker.py --download
.\start.ps1
```

打开 [本地界面](http://127.0.0.1:7860)。仓库附带与评测题库对应的 [13 份产品手册 PDF](data/manuals/)。首次运行时，在“文档管理”页选择该目录下的 PDF，点击“添加到知识库”，等待入库完成后再提问；也可以上传自己的 PDF 或 Markdown。

当前为本地单用户模式，重排序在 CPU 执行。知识库存储在本机，提问及检索片段会发送至配置的模型 API。可选 [Docker 配置](project/Dockerfile)，需连接外部 Ollama 并挂载重排序模型。

## 评测

在 **13 份手册、1,398 个子块**的知识库上完成以下评测：

| 任务 | 规模 | 结果 |
| --- | --- | --- |
| 普通问答 | 82 道题 | RAGAS AnswerAccuracy **0.9970**，Context Precision **0.9166** |
| 边界验证 | 20 组场景、25 轮对话 | 25 轮均通过预设行为规则 |

问答与裁判采用相同模型配置；以上为固定题库的自动评测结果。

- **题库**：[70 道普通题](notebooks/data/manual_ragas_qa_70.json) · [12 道新手册题](notebooks/data/manual_ragas_qa_holdout_12.json) · [20 组边界题](notebooks/data/manual_boundary_cases_20.json)
- **评分**：[82 题逐题结果](notebooks/results/普通题82题评分.csv) · [边界逐轮结果](notebooks/results/边界20组逐轮结果.csv)
- **对照**：[检索与重排序](notebooks/results/候选与重排十题对照.csv) · [Agent 十题流程](notebooks/results/历史Agent十题对照.csv)

## 许可

源码采用 [MIT 许可证](LICENSE)，保留原版权声明。PDF 解析依赖 [PyMuPDF（AGPL／商业双重许可）](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright)，其余依赖和模型遵循各自许可。示例手册 PDF 的版权及使用要求以原文件声明为准，不适用本项目的 MIT 许可证；模型权重需另行下载。
