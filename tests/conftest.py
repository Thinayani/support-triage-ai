import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml" / "pipeline"))

os.environ.setdefault("TRIAGE_API_KEYS", "test-key-0123456789abcdef")
os.environ.setdefault("ENABLE_FAULT_INJECTION", "true")
os.environ.setdefault("FM_PROVIDER", "mock")
os.environ.setdefault("ML_BACKEND", "local")
