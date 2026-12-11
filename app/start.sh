#!/bin/sh
set -eu
export DATABASE_PATH=/data/ecommerce.sqlite
export CHROMA_DB_DIR=/data/chroma_db
export HF_HOME=/data/huggingface
mkdir -p /data
if [ ! -f "$DATABASE_PATH" ]; then
    cp /app/seed.sqlite "$DATABASE_PATH.tmp"
    mv "$DATABASE_PATH.tmp" "$DATABASE_PATH"
fi
exec uvicorn app.api:app --host 0.0.0.0 --port "${PORT:-8000}"
