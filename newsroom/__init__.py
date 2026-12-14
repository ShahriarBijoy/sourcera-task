"""Load .env before anything else, so the keys are there for OpenRouter and Hugging Face."""
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

if hasattr(sys.stdout, "reconfigure"):  # a Windows console can otherwise fail on some letters
    sys.stdout.reconfigure(encoding="utf-8")
