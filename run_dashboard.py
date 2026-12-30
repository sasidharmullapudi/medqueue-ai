#!/usr/bin/env python3
"""Launch the MedQueue AI dashboard.

Usage:  python run_dashboard.py [--port 8000]
Then open http://127.0.0.1:8000
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn
    print(f"MedQueue AI dashboard: http://{args.host}:{args.port}")
    uvicorn.run("app.main:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
