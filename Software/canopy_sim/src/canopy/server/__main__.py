"""실행: .venv\\Scripts\\python.exe -m canopy.server  → http://127.0.0.1:8000"""
import argparse

import uvicorn

from .app import create_app

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    # 127.0.0.1에만 열어 외부에서 접근하지 못하게 한다
    uvicorn.run(create_app(), host="127.0.0.1", port=a.port, log_level="info")
