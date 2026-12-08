"""LogPulse entry point — run the FastAPI server.

Usage (from projects/logpulse):
    python -m uvicorn main:app --reload
    # or
    python main.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from api.main import app  # noqa: F401

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
