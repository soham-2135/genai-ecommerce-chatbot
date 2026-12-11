"""Centralized, deployment-safe paths for application resources and data."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESOURCES_DIR = Path(os.environ.get("RESOURCES_DIR", PROJECT_ROOT / "resources"))
DATABASE_PATH = Path(os.environ.get("DATABASE_PATH", PROJECT_ROOT / "ecommerce.sqlite"))
CHROMA_DB_DIR = Path(os.environ.get("CHROMA_DB_DIR", RESOURCES_DIR / "chroma_db"))
