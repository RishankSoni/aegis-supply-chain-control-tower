#!/usr/bin/env bash
# AEGIS — one-command launcher
set -e
cd "$(dirname "$0")/backend"

echo "▸ Installing dependencies..."
pip install -r requirements.txt

echo "▸ Generating mock datasets (ERP/MES/feed stand-ins)..."
python data/generate_data.py

echo "▸ Starting AEGIS API + UI at http://localhost:8000 ..."
echo "  (open that URL in your browser; Ctrl+C to stop)"
uvicorn app:app --host 0.0.0.0 --port 8000
