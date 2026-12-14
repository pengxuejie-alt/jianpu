# 公网服务器一键部署镜像 (适用于 Ubuntu/Debian Linux 云服务器，支持 CPU 或 NVIDIA GPU)
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUTF8=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1

# 安装 FFmpeg、音频编解码底层库及思源黑体/思源宋体中文字体（供 PDF 简谱高清矢量排版）
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    fonts-noto-cjk \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade "pip<25" "setuptools>=68.0,<81.0" wheel && \
    pip install -r /app/requirements.txt && \
    pip install "setuptools>=68.0,<81.0"

COPY . /app

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
