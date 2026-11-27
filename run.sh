#!/bin/bash
# Start the voice agent: http://127.0.0.1:7861 (hands-free; add ?mode=ptt for push-to-talk). Stop with Ctrl+C.
cd "$(dirname "$0")"
grep -qE "^GEMINI_API_KEY=[A-Za-z0-9._-]{20,}" .env 2>/dev/null || { echo "Put your Gemini key in .env first (cp .env.example .env)"; exit 1; }
[ -x .venv/bin/python ] || { echo "First-time setup: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt  (and install ffmpeg)"; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg not found: install it first (macOS: brew install ffmpeg)"; exit 1; }
PORT="${PORT:-7861}" exec .venv/bin/python -m interview.web
