FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/data

WORKDIR /srv
COPY requirements.txt .
# A clean-machine `docker compose up` must answer /health within 60 s, and downloading
# dependencies was most of the build:
#  - uv downloads in parallel (pip is serial);
#  - PyMuPDF 2.x hard-requires its optional layout/LLM add-ons (onnxruntime, numpy, networkx,
#    ~45 MB) that this service never imports, so PyMuPDF is installed without dependencies.
#    Parsing all sample and edge-case files gives byte-identical results either way.
RUN pip install uv==0.13.10 \
    && grep -v '^pymupdf' requirements.txt > /tmp/req.txt \
    && uv pip install --system --no-cache -r /tmp/req.txt \
    && uv pip install --system --no-cache --no-deps "$(grep '^pymupdf' requirements.txt)" \
    && pip uninstall -y uv && rm /tmp/req.txt \
    && python -c "import pymupdf, fastapi, redis, openpyxl, docx, dateutil, httpx, multipart; print('deps ok')"

COPY app ./app

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data && chown -R appuser /data
USER appuser

EXPOSE 8080
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8080"]
