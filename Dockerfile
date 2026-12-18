FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FLASK_DEBUG=false \
    TESSERACT_CMD=/usr/bin/tesseract \
    DB_PATH=/tmp/lexdetect/predictions.db \
    UPLOAD_FOLDER=/tmp/lexdetect/uploads \
    REPORTS_FOLDER=/tmp/lexdetect/reports

# Install Tesseract OCR with English language pack and minimal cleanup
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng && \
    rm -rf /var/lib/apt/lists/*

# Create non-root application user
RUN addgroup --system appgroup && \
    adduser --system --ingroup appgroup appuser

WORKDIR /app

# Install runtime Python dependencies first for layer caching
COPY requirements.txt ./
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy only required application code, frontend assets, and 4 runtime ML artifacts
COPY app.py database.py ./
COPY templates/ ./templates/
COPY static/ ./static/
COPY model/model.pkl \
     model/vectorizer.pkl \
     model/legal_subtype_model_6class.pkl \
     model/legal_subtype_encoder_6class.pkl \
     ./model/

# Ensure runtime directories exist and are writable by the non-root user
RUN mkdir -p /app/uploads /app/reports /tmp/lexdetect/uploads /tmp/lexdetect/reports && \
    chown -R appuser:appgroup /app /tmp/lexdetect

USER appuser

EXPOSE 10000

CMD ["sh", "-c", "exec gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:${PORT:-10000} app:app"]
