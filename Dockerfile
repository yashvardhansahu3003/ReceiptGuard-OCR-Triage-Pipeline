FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY schemas/ ./schemas/
COPY models/ ./models/
COPY scripts/ ./scripts/
COPY data/samples/ ./data/samples/

RUN pip install --no-cache-dir --no-deps -e .

ENTRYPOINT ["receiptguard"]
CMD ["--help"]
