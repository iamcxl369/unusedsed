
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# ls
Dockerfile.cosyvoice  Dockerfile.funasr  Dockerfile.main  tts_server.py
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# cat Dockerfile.cosyvoice 
FROM nvidia/cuda:12.1.1-runtime-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV COSYVOICE_MODEL_DIR=/data/models/iic/CosyVoice2-0.5B
ENV TTS_HOST=0.0.0.0
ENV TTS_PORT=8002

RUN apt-get update && apt-get install -y \
    python3.10 python3-pip git ffmpeg libsndfile1 libportaudio2 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 appuser

RUN pip3 install --no-cache-dir \
    torch==2.3.0 \
    torchvision==0.18.0 \
    torchaudio==2.3.0 \
    --index-url https://download.pytorch.org/whl/cu121

RUN pip3 install --no-cache-dir \
    cosyvoice==0.3.0 \
    funasr==1.1.5 \
    fastapi==0.111.0 \
    uvicorn==0.30.0 \
    soundfile==0.12.1 \
    resampy==0.4.2 \
    onnxruntime==1.19.0

WORKDIR /app
COPY tts_server.py /app/tts_server.py
RUN chown -R appuser:appuser /app

USER appuser
EXPOSE 8002

CMD ["python3", "/app/tts_server.py"]
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# 

root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# cat Dockerfile.funasr 
FROM nvidia/cuda:12.1.1-runtime-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3.10 python3-pip git ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 appuser

RUN pip3 install --no-cache-dir \
    torch==2.3.0 \
    torchvision==0.18.0 \
    torchaudio==2.3.0 \
    --index-url https://download.pytorch.org/whl/cu121

RUN pip3 install --no-cache-dir \
    funasr==1.1.5 \
    funasr-runtime==0.0.4 \
    onnxruntime-gpu==1.19.0

USER appuser
EXPOSE 8003

CMD ["python3", "-m", "funasr.runtime.python.websocket.funasr_wss_server", \
     "--host", "0.0.0.0", "--port", "8003", \
     "--asr_model", "iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404", \
     "--vad_model", "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", \
     "--punc_model", "iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch", \
     "--device", "cuda"]
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# 

root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# cat Dockerfile.main 
FROM nvidia/cuda:12.1.1-runtime-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV COSYVOICE_URL=http://tts:8002
ENV FUNASR_URL=ws://asr:8003

RUN apt-get update && apt-get install -y \
    python3.10 python3-pip git ffmpeg libsndfile1 libportaudio2 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 appuser

RUN pip3 install --no-cache-dir \
    torch==2.3.0 \
    torchvision==0.18.0 \
    torchaudio==2.3.0 \
    --index-url https://download.pytorch.org/whl/cu121

RUN pip3 install --no-cache-dir \
    aiohttp==3.9.5 \
    websockets==12.0 \
    pyyaml==6.0.1 \
    numpy==1.26.4 \
    openai==1.30.1 \
    resampy==0.4.2 \
    soundfile==0.12.1 \
    pytest==8.2.0 \
    pytest-asyncio==0.23.7

COPY --chown=appuser:appuser AIAvatar /app/AIAvatar

WORKDIR /app/AIAvatar
USER appuser

EXPOSE 8010

CMD ["python3", "main.py", \
     "--avatar_id", "wav2lip_avatar_female_model", \
     "--port", "8010", \
     "--tts", "cosyvoice", \
     "--REF_FILE", "中文女", \
     "--batch_size", "32"]
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# 

root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# cat tts_server.py 
"""CosyVoice2 TTS 流式 HTTP 服务（端口 8002）"""
from __future__ import annotations
import logging
import os
import sys
import time
from typing import Generator

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, "/app")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tts_server")

MODEL_DIR = os.getenv("COSYVOICE_MODEL_DIR", "/data/models/iic/CosyVoice2-0.5B")
SERVER_HOST = os.getenv("TTS_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("TTS_PORT", "8002"))

app = FastAPI(title="CosyVoice2 TTS Server", version="1.0.0")
_model = None


def _get_model():
    global _model
    if _model is None:
        logger.info(f"Loading CosyVoice2 model from {MODEL_DIR} ...")
        t0 = time.perf_counter()
        from cosyvoice.cli.cosyvoice import CosyVoice2
        _model = CosyVoice2(MODEL_DIR, load_jit=True)
        logger.info(f"Model loaded in {time.perf_counter()-t0:.2f}s")
    return _model


class TTSRequest(BaseModel):
    text: str
    speaker: str = "中文女"
    speed: float = 1.0


@app.get("/health")
def health():
    return JSONResponse({"status": "ok", "model_loaded": _model is not None})


@app.post("/warmup")
def warmup():
    model = _get_model()
    for _ in model.inference_sft("预热", "中文女", stream=False):
        pass
    return JSONResponse({"status": "warmed_up"})


@app.post("/tts/stream")
def tts_stream(req: TTSRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text 不能为空")
    model = _get_model()

    def _generate() -> Generator[bytes, None, None]:
        t0 = time.perf_counter()
        first = True
        try:
            for chunk in model.inference_sft(
                req.text, req.speaker, stream=True, speed=req.speed
            ):
                audio = chunk["tts_speech"].numpy()
                if first:
                    logger.info(
                        f"TTS首包延迟: {(time.perf_counter()-t0)*1000:.0f}ms "
                        f"text='{req.text[:15]}' speaker={req.speaker}"
                    )
                    first = False
                yield (audio * 32767).astype(np.int16).tobytes()
        except Exception as e:
            logger.exception(f"TTS error: {e}")

    return StreamingResponse(_generate(), media_type="audio/pcm")


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=SERVER_HOST,
        port=SERVER_PORT,
        log_level="info",
        access_log=False,
    )
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# 

root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy# cat docker-compose.yml 
version: '3.9'

services:
  llm:
    image: vllm/vllm-openai:v0.4.3
    runtime: nvidia
    container_name: aiavatar-llm
    environment:
      - NVIDIA_VISIBLE_DEVICES=0
    volumes:
      - /data/models:/data/models
    command:
      - --model
      - /data/models/Qwen/Qwen2.5-7B-Instruct-AWQ
      - --quantization
      - awq
      - --dtype
      - float16
      - --max-model-len
      - "4096"
      - --max-num-seqs
      - "4"
      - --gpu-memory-utilization
      - "0.35"
      - --port
      - "8001"
      - --host
      - 0.0.0.0
    ports:
      - "8001:8001"
    healthcheck:
      test: ["CMD", "curl", "-sf", "http://localhost:8001/v1/models"]
      interval: 30s
      timeout: 10s
      retries: 15
      start_period: 180s
    restart: unless-stopped
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  tts:
    build:
      context: .
      dockerfile: dockerfiles/Dockerfile.cosyvoice
    image: aiavatar-cosyvoice:2.0
    runtime: nvidia
    container_name: aiavatar-tts
    environment:
      - NVIDIA_VISIBLE_DEVICES=0
      - COSYVOICE_MODEL_DIR=/data/models/iic/CosyVoice2-0.5B
      - TTS_HOST=0.0.0.0
      - TTS_PORT=8002
    volumes:
      - /data/models:/data/models
    ports:
      - "8002:8002"
    healthcheck:
      test: ["CMD", "curl", "-sf", "http://localhost:8002/health"]
      interval: 30s
      timeout: 10s
      retries: 5
      start_period: 60s
    restart: unless-stopped
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  asr:
    build:
      context: .
      dockerfile: dockerfiles/Dockerfile.funasr
    image: aiavatar-funasr:1.1.5
    runtime: nvidia
    container_name: aiavatar-asr
    environment:
      - NVIDIA_VISIBLE_DEVICES=0
    volumes:
      - /data/models:/data/models
    ports:
      - "8003:8003"
    healthcheck:
      test: ["CMD-SHELL", "python3 -c \"import asyncio, websockets, json; asyncio.run(websockets.connect('ws://localhost:8003'))\""]
      interval: 30s
      timeout: 10s
      retries: 5
      start_period: 60s
    restart: unless-stopped
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  aiavatar:
    build:
      context: .
      dockerfile: dockerfiles/Dockerfile.main
    image: aiavatar-main:latest
    runtime: nvidia
    container_name: aiavatar-main
    environment:
      - NVIDIA_VISIBLE_DEVICES=0
      - COSYVOICE_URL=http://tts:8002
      - FUNASR_URL=ws://asr:8003
    volumes:
      - ./AIAvatar:/app/AIAvatar
      - /data/models:/data/models
    ports:
      - "8010:8010"
    depends_on:
      llm:
        condition: service_healthy
      tts:
        condition: service_healthy
      asr:
        condition: service_healthy
    restart: unless-stopped
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

networks:
  default:
    name: aiavatar-net
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy# 

root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# cat 1_setup_env.sh 
#!/bin/bash
set -e

echo "================================================"
echo "  AIAvatar 私有化部署 - 环境初始化脚本"
echo "  执行顺序: 1) setup_env.sh  2) download_models.sh  3) build_all.sh  4) start_all.sh"
echo "================================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="/var/log/aiavatar"
MODEL_DIR="/data/models"

echo ""
echo "[1/7] 创建目录结构..."
mkdir -p "$MODEL_DIR"
mkdir -p "$LOG_DIR"
mkdir -p "$DEPLOY_DIR/dockerfiles"
mkdir -p "$DEPLOY_DIR/scripts"
mkdir -p "$DEPLOY_DIR/AIAvatar"
echo "  ✅ 目录创建完成"

echo ""
echo "[2/7] 检查 NVIDIA 驱动..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits
    echo "  ✅ NVIDIA 驱动正常"
else
    echo "  ❌ nvidia-smi 未找到，请先安装 NVIDIA 驱动"
    exit 1
fi

echo ""
echo "[3/7] 安装 Docker（如果未安装）..."
if ! command -v docker &> /dev/null; then
    curl -fsSL https://get.docker.com | sh
    systemctl enable docker
    echo "  ✅ Docker 安装完成"
else
    echo "  ✅ Docker 已安装: $(docker --version)"
fi

echo ""
echo "[4/7] 安装 NVIDIA Container Toolkit..."
if ! docker run --rm --gpus all nvidia/cuda:12.1.1-runtime-ubuntu20.04 nvidia-smi &> /dev/null; then
    distribution=$(. /etc/os-release && echo "$ID$VERSION_ID")
    curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | apt-key add -
    curl -s -L "https://nvidia.github.io/nvidia-docker/${distribution}/nvidia-docker.list" | tee /etc/apt/sources.list.d/nvidia-docker.list
    apt-get update && apt-get install -y nvidia-container-toolkit
    systemctl restart docker
    echo "  ✅ NVIDIA Container Toolkit 安装完成"
else
    echo "  ✅ NVIDIA Container Toolkit 已可用"
fi

echo ""
echo "[5/7] 安装 Docker Compose..."
if ! command -v docker-compose &> /dev/null; then
    curl -L "https://github.com/docker/compose/releases/download/v2.24.0/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
    chmod +x /usr/local/bin/docker-compose
    echo "  ✅ Docker Compose 安装完成"
else
    echo "  ✅ Docker Compose 已安装: $(docker-compose --version)"
fi

echo ""
echo "[6/7] 验证 Docker NVIDIA 支持..."
if docker run --rm --gpus all nvidia/cuda:12.1.1-runtime-ubuntu20.04 nvidia-smi &> /dev/null; then
    echo "  ✅ Docker NVIDIA 支持验证通过"
else
    echo "  ❌ Docker NVIDIA 支持验证失败，请重启 Docker: systemctl restart docker"
    exit 1
fi

echo ""
echo "[7/7] 验证阿里云镜像加速（可选）..."
if grep -q "mirrors.cloud.aliyuncs.com" /etc/docker/daemon.json 2>/dev/null || [ -f /etc/docker/daemon.json ]; then
    echo "  ℹ️  Docker 镜像配置已存在"
else
    mkdir -p /etc/docker
    cat > /etc/docker/daemon.json << 'EOF'
{
    "registry-mirrors": [
        "https://docker.mirrors.aliyuncs.com",
        "https://dockerhub.azk8s.cn"
    ],
    "runtimes": {
        "nvidia": {
            "path": "nvidia-container-runtime",
            "runtimeArgs": []
    }
}
EOF
    systemctl restart docker
    echo "  ✅ 阿里云镜像加速已配置"
fi

echo ""
echo "================================================"
echo "  环境初始化完成！"
echo "================================================"
echo ""
echo "下一步操作:"
echo "  2) bash $SCRIPT_DIR/download_models.sh"
echo "     （下载模型约 8GB，根据带宽耗时 10-30 分钟）"
echo ""
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# 

root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# cat 2_download_models.sh 
#!/bin/bash
set -e

echo "================================================"
echo "  AIAvatar 私有化部署 - 模型下载脚本"
echo "  执行顺序: 1) setup_env.sh  2) download_models.sh  3) build_all.sh  4) start_all.sh"
echo "================================================"

MODEL_DIR="/data/models"
LOG_FILE="/var/log/aiavatar/download_models.log"

mkdir -p "$MODEL_DIR"

echo ""
echo "[1/4] 安装 modelscope 下载工具..."
pip3 install modelscope -q
echo "  ✅ modelscope 安装完成"

echo ""
echo "[2/4] 下载 LLM 模型 (Qwen2.5-7B-Instruct-AWQ)..."
echo "  预计大小: ~4.5GB"
python3 -c "
from modelscope import snapshot_download
snapshot_download('Qwen/Qwen2.5-7B-Instruct-AWQ', cache_dir='$MODEL_DIR')
" 2>&1 | tee -a "$LOG_FILE"
echo "  ✅ LLM 模型下载完成"

echo ""
echo "[3/4] 下载 TTS 模型 (CosyVoice2-0.5B)..."
echo "  预计大小: ~1.5GB"
python3 -c "
from modelscope import snapshot_download
snapshot_download('iic/CosyVoice2-0.5B', cache_dir='$MODEL_DIR')
" 2>&1 | tee -a "$LOG_FILE"
echo "  ✅ TTS 模型下载完成"

echo ""
echo "[4/4] 下载 ASR 模型 (FunASR 三件套)..."
echo "  预计大小: ~1.6GB"
python3 -c "
from modelscope import snapshot_download
snapshot_download('iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404', cache_dir='$MODEL_DIR')
snapshot_download('iic/speech_fsmn_vad_zh-cn-16k-common-pytorch', cache_dir='$MODEL_DIR')
snapshot_download('iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch', cache_dir='$MODEL_DIR')
" 2>&1 | tee -a "$LOG_FILE"
echo "  ✅ ASR 模型下载完成"

echo ""
echo "================================================"
echo "  模型下载完成！"
echo "================================================"
echo ""
echo "验证模型文件:"
du -sh "$MODEL_DIR"/* 2>/dev/null | head -10
echo ""
echo "下一步操作:"
echo "  3) bash $SCRIPT_DIR/../build_all.sh"
echo "     （构建 Docker 镜像，约 30-60 分钟，仅需执行一次）"
echo ""
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# 


root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# cat 3_build_all.sh 
#!/bin/bash
set -e

echo "================================================"
echo "  AIAvatar 私有化部署 - 构建所有 Docker 镜像"
echo "  执行顺序: 1) setup_env.sh  2) download_models.sh  3) build_all.sh  4) start_all.sh"
echo "================================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="/var/log/aiavatar"
BUILD_LOG="/var/log/aiavatar/build.log"

mkdir -p "$LOG_DIR"

echo ""
echo "[1/4] 拉取 vLLM 官方镜像（无需 build）..."
docker pull vllm/vllm-openai:v0.4.3 2>&1 | tee -a "$BUILD_LOG"
echo "  ✅ vLLM 镜像就绪"

echo ""
echo "[2/4] 构建 CosyVoice2 TTS 镜像..."
echo "  预计耗时: 15-25 分钟（首次）"
docker build \
  -f "$DEPLOY_DIR/dockerfiles/Dockerfile.cosyvoice" \
  -t aiavatar-cosyvoice:2.0 \
  "$DEPLOY_DIR/dockerfiles" 2>&1 | tee -a "$BUILD_LOG"
echo "  ✅ CosyVoice2 镜像构建完成"

echo ""
echo "[3/4] 构建 FunASR ASR 镜像..."
echo "  预计耗时: 10-20 分钟（首次）"
docker build \
  -f "$DEPLOY_DIR/dockerfiles/Dockerfile.funasr" \
  -t aiavatar-funasr:1.1.5 \
  "$DEPLOY_DIR/dockerfiles" 2>&1 | tee -a "$BUILD_LOG"
echo "  ✅ FunASR 镜像构建完成"

echo ""
echo "[4/4] 构建 AIAvatar 主服务镜像..."
echo "  预计耗时: 5-10 分钟（首次）"
docker build \
  -f "$DEPLOY_DIR/dockerfiles/Dockerfile.main" \
  -t aiavatar-main:latest \
  "$DEPLOY_DIR" 2>&1 | tee -a "$BUILD_LOG"
echo "  ✅ AIAvatar 主服务镜像构建完成"

echo ""
echo "================================================"
echo "  所有镜像构建完成！"
echo "================================================"
echo ""
echo "镜像清单:"
docker images | grep aiavatar
echo ""
echo "下一步操作:"
echo "  4) bash $SCRIPT_DIR/../start_all.sh"
echo ""
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# 

root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# cat 4_check_health.sh 
#!/bin/bash

echo "================================================"
echo "  AIAvatar 私有化部署 - 健康检查"
echo "================================================"

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(dirname "$DEPLOY_DIR")"

cd "$DEPLOY_DIR"

echo ""
echo "[GPU 状态]"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits \
  | awk -F',' '{printf "  GPU: %s | 显存: %s/%sMB | 利用率: %s%%\n", $1, $2, $3, $4}'

echo ""
echo "[容器状态]"
docker-compose ps

echo ""
echo "[LLM 服务 - vLLM :8001]"
curl -sf http://localhost:8001/v1/models > /dev/null 2>&1 \
  && echo "  ✅ vLLM 正常" \
  || echo "  ❌ vLLM 异常 (检查: docker-compose logs llm)"

echo ""
echo "[TTS 服务 - CosyVoice2 :8002]"
curl -sf http://localhost:8002/health > /dev/null 2>&1 \
  && echo "  ✅ CosyVoice2 正常" \
  || echo "  ❌ CosyVoice2 异常 (检查: docker-compose logs tts)"

echo ""
echo "[ASR 服务 - FunASR :8003]"
python3 -c "
import asyncio, websockets, json, sys
async def check():
    try:
        async with websockets.connect('ws://localhost:8003', open_timeout=5) as ws:
            print('  ✅ FunASR WebSocket 正常')
            return
    except Exception as e:
        print('  ❌ FunASR 异常:', str(e)[:50])
asyncio.run(check())
" 2>/dev/null || echo "  ⚠️  Python websockets 未安装，跳过 ASR 检查"

echo ""
echo "[主服务 - AIAvatar :8010]"
curl -sf http://localhost:8010/api/avatars > /dev/null 2>&1 \
  && echo "  ✅ AIAvatar 主服务正常" \
  || echo "  ❌ AIAvatar 主服务异常 (检查: docker-compose logs aiavatar)"

echo ""
echo "[磁盘空间]"
df -h /data /opt 2>/dev/null | tail -n +2 | awk '{printf "  %s: 已用 %s / 总计 %s\n", $6, $3, $2}'

echo ""
echo "详细日志查看:"
echo "  cd $DEPLOY_DIR && docker-compose logs -f [llm|tts|asr|aiavatar]"
echo ""
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# 

root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# cat 4_start_all.sh 
#!/bin/bash
set -e

echo "================================================"
echo "  AIAvatar 私有化部署 - 启动所有服务"
echo "  执行顺序: 1) setup_env.sh  2) download_models.sh  3) build_all.sh  4) start_all.sh"
echo "================================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(dirname "$SCRIPT_DIR")"

echo ""
echo "[1/2] 停止已有容器（如有）..."
cd "$DEPLOY_DIR"
docker-compose down 2>/dev/null || true
echo "  ✅ 环境就绪"

echo ""
echo "[2/2] 启动所有服务..."
docker-compose up -d
echo "  ✅ 服务启动中..."

echo ""
echo "================================================"
echo "  服务启动完成！"
echo "================================================"
echo ""
echo "查看服务状态:"
echo "  cd $DEPLOY_DIR && docker-compose ps"
echo ""
echo "查看服务日志:"
echo "  cd $DEPLOY_DIR && docker-compose logs -f"
echo ""
echo "各服务首次启动需要加载模型，请等待 2-5 分钟："
echo "  - vLLM (LLM) : 约 60-120 秒"
echo "  - CosyVoice2 (TTS) : 约 30-60 秒"
echo "  - FunASR (ASR) : 约 30-60 秒"
echo ""
echo "健康检查:"
echo "  bash $SCRIPT_DIR/4_check_health.sh"
echo ""
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# 

root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# cat rollback.sh 
#!/bin/bash
set -e

echo "================================================"
echo "  AIAvatar 私有化部署 - 回退脚本"
echo "================================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(dirname "$SCRIPT_DIR")"

cd "$DEPLOY_DIR"

echo ""
echo "[1/3] 停止并删除所有容器..."
docker-compose down --volumes --remove-orphans
echo "  ✅ 容器已清理"

echo ""
echo "[2/3] 删除所有自定义镜像..."
docker rmi aiavatar-cosyvoice:2.0 aiavatar-funasr:1.1.5 aiavatar-main:latest 2>/dev/null || true
echo "  ✅ 镜像已清理"

echo ""
echo "[3/3] 恢复 AIAvatar 代码目录..."
if [ -d "/opt/AIAvatar" ]; then
    cp -r /opt/AIAvatar /opt/AIAvatar_private_backup_$(date +%Y%m%d_%H%M%S) 2>/dev/null || true
    echo "  ℹ️  /opt/AIAvatar 保留在原位"
else
    echo "  ℹ️  /opt/AIAvatar 不存在，无需恢复"
fi

echo ""
echo "================================================"
echo "  回退完成！"
echo "================================================"
echo ""
echo "重新部署:"
echo "  cd $DEPLOY_DIR"
echo "  bash scripts/3_build_all.sh"
echo "  bash scripts/4_start_all.sh"
echo ""
echo "如需恢复原有公有云部署（需备份存在）:"
echo "  cp /opt/AIAvatar_backup_*/config.yml /opt/AIAvatar/config.yml"
echo "  cd /opt/AIAvatar && python3 main.py"
echo ""
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# 

root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# cat stop_all.sh 
#!/bin/bash
set -e

echo "================================================"
echo "  AIAvatar 私有化部署 - 停止所有服务"
echo "================================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(dirname "$SCRIPT_DIR")"

cd "$DEPLOY_DIR"

echo ""
echo "停止所有容器..."
docker-compose down

echo ""
echo "清理无名卷（如需）..."
docker volume prune -f

echo ""
echo "================================================"
echo "  所有服务已停止"
echo "================================================"
echo ""
echo "重新启动:"
echo "  bash $SCRIPT_DIR/../start_all.sh"
echo ""
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/scripts# 

报错信息：
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# bash /opt/deploy/scripts/3_build_all.sh
================================================
  AIAvatar 私有化部署 - 构建所有 Docker 镜像
  执行顺序: 1) setup_env.sh  2) download_models.sh  3) build_all.sh  4) start_all.sh
================================================

[1/4] 拉取 vLLM 官方镜像（无需 build）...
Error response from daemon: failed to resolve reference "docker.io/vllm/vllm-openai:v0.4.3": docker.io/vllm/vllm-openai:v0.4.3: not found
  ✅ vLLM 镜像就绪

[2/4] 构建 CosyVoice2 TTS 镜像...
  预计耗时: 15-25 分钟（首次）
#0 building with "default" instance using docker driver

#1 [internal] load build definition from Dockerfile.cosyvoice
#1 transferring dockerfile: 931B done
#1 DONE 0.0s

#2 [internal] load metadata for docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04
#2 ERROR: docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04: not found
------
 > [internal] load metadata for docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04:
------
Dockerfile.cosyvoice:1
--------------------
   1 | >>> FROM nvidia/cuda:12.1.1-runtime-ubuntu20.04
   2 |     
   3 |     ENV DEBIAN_FRONTEND=noninteractive
--------------------
ERROR: failed to build: failed to solve: nvidia/cuda:12.1.1-runtime-ubuntu20.04: failed to resolve source metadata for docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04: docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04: not found
  ✅ CosyVoice2 镜像构建完成

[3/4] 构建 FunASR ASR 镜像...
  预计耗时: 10-20 分钟（首次）
#0 building with "default" instance using docker driver

#1 [internal] load build definition from Dockerfile.funasr
#1 transferring dockerfile: 1.00kB done
#1 DONE 0.0s

#2 [internal] load metadata for docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04
#2 ERROR: docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04: not found
------
 > [internal] load metadata for docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04:
------
Dockerfile.funasr:1
--------------------
   1 | >>> FROM nvidia/cuda:12.1.1-runtime-ubuntu20.04
   2 |     
   3 |     ENV DEBIAN_FRONTEND=noninteractive
--------------------
ERROR: failed to build: failed to solve: nvidia/cuda:12.1.1-runtime-ubuntu20.04: failed to resolve source metadata for docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04: docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04: not found
  ✅ FunASR 镜像构建完成

[4/4] 构建 AIAvatar 主服务镜像...
  预计耗时: 5-10 分钟（首次）
#0 building with "default" instance using docker driver

#1 [internal] load build definition from Dockerfile.main
#1 transferring dockerfile: 1.10kB done
#1 DONE 0.0s

#2 [internal] load metadata for docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04
#2 ERROR: docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04: not found
------
 > [internal] load metadata for docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04:
------
Dockerfile.main:1
--------------------
   1 | >>> FROM nvidia/cuda:12.1.1-runtime-ubuntu20.04
   2 |     
   3 |     ENV DEBIAN_FRONTEND=noninteractive
--------------------
ERROR: failed to build: failed to solve: nvidia/cuda:12.1.1-runtime-ubuntu20.04: failed to resolve source metadata for docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04: docker.io/nvidia/cuda:12.1.1-runtime-ubuntu20.04: not found
  ✅ AIAvatar 主服务镜像构建完成

================================================
  所有镜像构建完成！
================================================

镜像清单:
WARNING: This output is designed for human readability. For machine-readable output, please use --format.
root@iZuf6j5eaz6gifuk16mqe1Z:/opt/deploy/dockerfiles# 
