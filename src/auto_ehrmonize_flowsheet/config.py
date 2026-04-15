"""
config.py
---------
Centralised defaults for auto-ehrmonize-flowsheet.

Paths default to ``~/.auto_ehrmonize_flowsheet/`` so the package works on any
machine without assuming the user's project directory. Override the
``AUTO_EHRMONIZE_HOME`` environment variable to relocate the data directory.
"""

from __future__ import annotations

import os
from pathlib import Path

# ── Embedding model ────────────────────────────────────────────────────────────
DEFAULT_MODEL_NAME: str = "sentence-transformers/all-mpnet-base-v2"

# ── Signature building ─────────────────────────────────────────────────────────
MAX_SAMPLE: int = 500
BATCH_SIZE: int = 64
MAX_TOKEN_LEN: int = 32
RANDOM_STATE: int = 42

# ── Data paths ─────────────────────────────────────────────────────────────────
_HOME = Path(
    os.environ.get("AUTO_EHRMONIZE_HOME", Path.home() / ".auto_ehrmonize_flowsheet")
)

BASE_DATA_DIR: str = str(_HOME / "vector_database")
VECTOR_DATABASE_DIR: str = str(Path(BASE_DATA_DIR) / "ehrmonize_flowsheet_chroma_db")
HDF5_VALUE_EMBEDDINGS_PATH: str = str(Path(BASE_DATA_DIR) / "value_embeddings.h5")

# ── Matching ───────────────────────────────────────────────────────────────────
DEFAULT_BASE_TOPK: int = 25
DEFAULT_TOPK: int = 10
DEFAULT_LABEL_SIM_THRESHOLD: float = 0.5
