"""Central configuration for LectureLab.

Secrets (the Neo4j password) are read from environment variables or a local
.env file that is never committed. Nothing secret is hardcoded here.
Copy .env.example to .env and fill in your own Neo4j password locally.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EXPORTS_DIR = BASE_DIR / "exports"
ASSETS_DIR = BASE_DIR / "assets"

RANDOM_SEED = 42  # fixed everywhere for reproducible splits and models
TEST_SIZE = 0.20


def _load_dotenv() -> None:
    """Load KEY=value lines from a local .env file, if one exists.

    A tiny hand-written loader keeps the project free of an extra dependency.
    Existing environment variables always win over .env values.
    """
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")  # set locally in .env
