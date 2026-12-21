"""Dataset-independent object-category normalization helpers."""

import gzip
import json
from pathlib import Path
from typing import Dict, Optional

from vlm.Labels import MP3D_ID_TO_NAME


def load_category_aliases(mapping_path: Optional[str] = None) -> Dict[str, str]:
    """Load an optional Habitat category-id mapping.

    HM3D episodes already expose human-readable category names and do not ship
    the MP3D validation file.  The old runners unconditionally opened that file
    and therefore failed before evaluating any HM3D episode.  This helper keeps
    the mapping optional and uses the stable ID table when it is available.
    """
    aliases: Dict[str, str] = {}
    if not mapping_path:
        return aliases
    path = Path(mapping_path)
    if not path.is_file():
        return aliases
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            mapping = json.load(stream).get("category_to_task_category_id", {})
    except (OSError, ValueError, TypeError):
        return aliases

    if not isinstance(mapping, dict):
        return aliases
    for category, category_id in mapping.items():
        try:
            index = int(category_id)
        except (TypeError, ValueError):
            continue
        if 0 <= index < len(MP3D_ID_TO_NAME):
            aliases[str(category)] = MP3D_ID_TO_NAME[index]
    return aliases


def normalize_category(label: object, aliases: Dict[str, str]) -> str:
    """Return a detector-friendly string for an episode category."""
    text = str(label).strip()
    return aliases.get(text, {"plant": "potted plant", "sofa": "couch", "tv_monitor": "tv"}.get(text, text))
