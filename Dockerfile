# DeepHolmes para un Space de Hugging Face (sdk: docker, app_port: 7860).
# Los pesos de imagen se descargan al construir desde un repositorio de modelos
# (--build-arg DFLAB_MODELOS_REPO=usuario/repo) o se copian de modelos/ del
# contexto (construcción local; ver scripts/preparar_space.sh). Incluye el
# detector de voz tropa-voice-mini (Apache-2.0, ~1,2 GB).
FROM python:3.12-slim

ARG DFLAB_MODELOS_REPO=""

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    DFLAB_MODELOS_DIR=/app/models

RUN useradd -m -u 1000 usuario
WORKDIR /app

# torch y torchvision (CPU) primero: capa pesada y estable
RUN pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

RUN pip install \
    fastapi==0.165.0 uvicorn==0.54.0 python-multipart==0.0.34 \
    numpy==2.5.4 scipy==1.18.1 pandas==3.0.6 scikit-learn==1.9.1 soundfile==0.14.0 pillow==13.0.0 \
    onnxruntime==1.31.0 timm==1.0.31 safetensors==0.8.0 transformers==5.20.2 \
    static-ffmpeg==3.0 huggingface_hub==2.2.0

# Pesos: descarga (solo los archivos necesarios) o copia local
COPY modelos/ /tmp/modelos-local/
RUN mkdir -p /app/models && \
    if [ -n "$DFLAB_MODELOS_REPO" ]; then \
      python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ['DFLAB_MODELOS_REPO'], local_dir='/app/models', allow_patterns=['commfor-384/config.json','commfor-384/model.safetensors','commfor-frontier-2026-08/config.json','commfor-frontier-2026-08/model.safetensors','commfor-frontier-2026-08/calibrator.json','tropa-voice-mini/config.json','tropa-voice-mini/serving_head.json','tropa-voice-mini/model.safetensors'])" ; \
    else \
      cp -r /tmp/modelos-local/. /app/models/ && rm -f /app/models/.vacio ; \
    fi && \
    rm -rf /tmp/modelos-local && \
    test -f /app/models/commfor-384/model.safetensors && \
    test -f /app/models/commfor-frontier-2026-08/model.safetensors && \
    test -f /app/models/tropa-voice-mini/model.safetensors

COPY src/ /app/src/
COPY web/app/ /app/web/app/
COPY config/ /app/config/

# static-ffmpeg baja su binario la primera vez y escribe junto al paquete:
# se hace al construir y se deja escribible para el usuario sin privilegios
RUN python -c "import static_ffmpeg; static_ffmpeg.add_paths()" && \
    chown -R usuario:usuario /app /usr/local/lib/python3.12/site-packages/static_ffmpeg
USER usuario

EXPOSE 7860
CMD ["python", "-m", "dflab.app.servidor"]
