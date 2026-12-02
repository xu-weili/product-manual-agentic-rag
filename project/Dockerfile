# 从项目根目录构建：docker build -f project/Dockerfile -t manual-agentic-rag .
# 对话使用配置的 API；Embedding 连接外部 Ollama，不在构建/启动时下载模型。
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    RAGAS_DO_NOT_TRACK=true

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .

# .env、现有知识库和模型由 .dockerignore 排除，运行时单独提供。
EXPOSE 7860
CMD ["python", "project/app.py"]
