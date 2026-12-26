#!/bin/bash
cd "$(dirname "$0")" || exit 1
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt || { echo "Instalasi gagal. Cek internet dan versi Python."; read -r; exit 1; }
(sleep 3; open http://127.0.0.1:5001) &
CORNVISION_PORT=5001 python app.py
