#!/bin/bash
set -e

# FastAPI backend -- loopback-only (127.0.0.1), NOT 0.0.0.0. If this bound
# to 0.0.0.0, Render's port auto-detection can pick it up as a second
# "open port" alongside Streamlit's and route/health-check to it instead --
# that's what caused the blank page + stray 0.0.0.0:8000 link.
# app.py still reaches it fine via localhost:8000, same container.
uvicorn api:app --host 127.0.0.1 --port 8000 &

# Give the backend a moment to bind before Streamlit's first request hits it
sleep 2

# Streamlit is the public-facing process. --server.port respects $PORT so
# this works unmodified on HF Spaces, Render, Railway, or `docker run -e PORT=...`
streamlit run app.py \
  --server.port="${PORT:-8501}" \
  --server.address=0.0.0.0 \
  --server.headless=true \
  --server.fileWatcherType=none \
  --browser.gatherUsageStats=false