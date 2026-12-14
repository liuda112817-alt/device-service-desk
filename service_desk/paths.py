from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "data"
POLICY_DOCS_DIR = PROJECT_ROOT / "docs"
POLICY_INDEX_DIR = DATA_DIR / "policy_chroma"
