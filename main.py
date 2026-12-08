"""
MEEK AI entry point.

Local:   python main.py
Render:  uvicorn main:app --host 0.0.0.0 --port $PORT
"""

import os

from app import app

__all__ = ["app"]

if __name__ == "__main__":
    import uvicorn

    try:
        port = int(os.getenv("PORT", "8000"))
    except ValueError:
        port = 8000

    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)