#!/bin/bash
set -e

# FastAPI backend -- internal only, not exposed outside the container.
# app.py already defaults RAG_API_URL to http://localhost:8000, which is
# correct here since both processes share one container's network namespace.
uvicorn api:app --host 127.0.0.1 --port 8000 &

# Give the backend a moment to bind before Streamlit's first request hits it
sleep 2

# Streamlit is the public-facing process. --server.port respects $PORT so
# this works unmodified on HF Spaces, Render, Railway, or `docker run -e PORT=...`
streamlit run app.py \
  --server.port="${PORT:-8501}" \
  --server.address=0.0.0.0 \
  --server.headless=true \
  --browser.gatherUsageStats=false
