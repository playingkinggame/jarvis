"""JARVIS entry point.   Usage:  python main.py     (then open http://127.0.0.1:8000)"""
import uvicorn

from backend.config import get_settings


def main() -> None:
    s = get_settings()
    uvicorn.run("hub.app:app", host=s.host, port=s.port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
