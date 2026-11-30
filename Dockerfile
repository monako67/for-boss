ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE} AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HEALTH_PORT=8000
ENV HF_HOME=/app/model_cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
WORKDIR /app
COPY requirements-api.txt requirements-full.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
COPY --chown=10001:10001 . .
RUN chown 10001:10001 /app
USER 10001:10001
CMD ["python3", "-m", "uvicorn", "health:app", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS test
USER root
RUN pip install --no-cache-dir -r requirements-dev.txt
USER 10001:10001

FROM runtime AS full
USER root
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-full.txt
USER 10001:10001

FROM full AS local-cli
CMD ["python3", "main.py"]
