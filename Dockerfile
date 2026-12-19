FROM python:3.11-slim

# tesseract spawns one OpenMP thread per visible core; on a CPU-throttled free
# instance that is thread thrash, not speed. Pin it to one thread.
ENV OMP_THREAD_LIMIT=1 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    TESSDATA_DIR=/app/assets/tessdata \
    SCAN_DB=/app/data/scan.db \
    PORT=8000

# tesseract + the C libraries WeasyPrint needs (pango/cairo) and fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr libpango-1.0-0 libpangoft2-1.0-0 libcairo2 libgdk-pixbuf-2.0-0 \
      libffi8 shared-mime-info fonts-dejavu-core curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Arabic + English OCR models (tessdata_best), ~27 MB, fetched at build time
RUN bash scripts/get_tessdata.sh /app/assets/tessdata && ls -la /app/assets/tessdata

RUN mkdir -p /app/data/uploads /app/data/reports
EXPOSE 8000
CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
