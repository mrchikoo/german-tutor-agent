FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    TUTOR_DB=/data/tutor.db HF_HOME=/data/hf \
    TUTOR_PUBLIC=1 TUTOR_DATA_DIR=/data/demo WHISPER_MODEL=base
WORKDIR /srv
COPY requirements.txt requirements-speech.txt ./
# Drop requirements-speech.txt from this line to build a smaller image without the pronunciation drill.
RUN pip install -r requirements.txt -r requirements-speech.txt
COPY app ./app
RUN useradd -m tutor && mkdir -p /data && chown tutor /data
USER tutor
VOLUME /data
EXPOSE 7860
# Default is shared-demo mode (TUTOR_PUBLIC=1): per-visitor data, rate limits, offline mock model. The real model is used
# only if ANTHROPIC_API_KEY and TUTOR_ACCESS_CODE are set and a visitor enters the code. For private personal use: -e TUTOR_PUBLIC=0.
CMD ["sh", "-c", "uvicorn app.main:app_factory --factory --host 0.0.0.0 --port ${PORT:-7860}"]
