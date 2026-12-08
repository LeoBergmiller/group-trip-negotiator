"""Load the curated catalog, the only source of venues, prices and ids."""

from __future__ import annotations

import logging
from pathlib import Path

from core.schemas import Catalog

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
REAL_CATALOG = DATA_DIR / "catalog.json"
STUB_CATALOG = DATA_DIR / "stub.json"


def load_catalog(path: str | None = None) -> Catalog:
    """Load and validate a catalog JSON file.

    Callers cache the result (the app and intake load it once per process; evals
    load their frozen copy once per run). Default: catalog/data/catalog.json if it exists, else catalog/data/stub.json.
    Must never invent or patch entries; invalid data raises pydantic.ValidationError.
    """
    resolved = (
        Path(path)
        if path
        else (REAL_CATALOG if REAL_CATALOG.exists() else STUB_CATALOG)
    )
    catalog = Catalog.model_validate_json(resolved.read_text(encoding="utf-8"))
    logger.info(
        "loaded catalog %s: %d destinations, %d lodgings, %d activities",
        resolved.name,
        len(catalog.destinations),
        len(catalog.lodgings),
        len(catalog.activities),
    )
    return catalog
