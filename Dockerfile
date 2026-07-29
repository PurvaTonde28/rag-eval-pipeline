FROM python:3.11-slim

WORKDIR /app

# build-essential: some chromadb/hnswlib wheels fall back to source builds
# on platforms without a matching prebuilt wheel -- cheap insurance.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Runtime dirs -- may not exist in a fresh checkout, and are gitignored
RUN mkdir -p data chroma_db

RUN chmod +x start.sh

# Platforms (HF Spaces, Render, Railway) inject their own $PORT at runtime;
# 8501 is just the local default for `docker run` without one set.
ENV PORT=8501
EXPOSE 8501

CMD ["./start.sh"]
