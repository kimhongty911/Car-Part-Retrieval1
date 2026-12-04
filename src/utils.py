"""Small helpers shared by all scripts."""
import random
import re
from pathlib import Path

from .config import IMAGE_EXTS


def list_images(root):
    """All image files under root, sorted."""
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def sample_images(paths, n, seed=0):
    """Random sample (so --limit does not just return the first class)."""
    paths = list(paths)
    if n and n < len(paths):
        return sorted(random.Random(seed).sample(paths, n))
    return paths


def class_name(path):
    """Class = name of the folder that contains the image."""
    return Path(path).parent.name


def split_name(path, root):
    """Detect train / val / test from the folder names *below* root."""
    parts = {p.lower() for p in Path(path).relative_to(root).parts[:-1]}
    for key, value in (("train", "train"), ("valid", "val"), ("val", "val"),
                       ("validation", "val"), ("test", "test")):
        if key in parts:
            return value
    return "unknown"


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---- part-number helpers (used by OCR and text search) ----
_PART_RE = re.compile(r"[A-Z0-9][A-Z0-9\-\./]{3,}[A-Z0-9]")


def part_candidates(texts):
    """Pull out strings that look like part numbers: >= 5 chars, contains a digit."""
    found = set()
    for t in texts:
        for m in _PART_RE.findall(str(t).upper()):
            if any(c.isdigit() for c in m):
                found.add(m)
    return sorted(found)


def normalize_part_number(s):
    """'ex-bp 10001' -> 'EXBP10001' so formatting differences do not matter."""
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())
