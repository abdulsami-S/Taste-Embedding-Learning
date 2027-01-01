import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

try:
    from src.projector import Projector
except ImportError:
    from projector import Projector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "recipes.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_CONFIG_PATH = RESULTS_DIR / "model_config.json"

MODEL_NAME = "all-MiniLM-L6-v2"
RANDOM_SEED = 42
PRIORITY = ["dessert", "breakfast", "salad", "soup", "casserole", "side", "lunch", "dinner"]
DIETARY_FILTERS = ("vegetarian", "vegan", "gluten-free")

_CATEGORY_PATTERN = re.compile(
    r"\b(?:desserts?|breakfasts?|salads?|soups?|casseroles?|sides?|lunch(?:es)?|dinners?)\b",
    flags=re.IGNORECASE,
)


def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main_category(terms) -> str:
    for p in PRIORITY:
        if p in terms:
            return p
    return "other"


def strip_label_words(text: str) -> str:
    """Remove the 8 main category words (and simple plurals) from text."""
    cleaned = _CATEGORY_PATTERN.sub("", str(text))
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = cleaned.strip(" -–—,.;:/|")
    return cleaned


def format_recipe_text(
    name: str,
    ingredients: list[str],
    tags: list[str] | None = None,
    strip_labels: bool = True,
) -> str:
    display_name = strip_label_words(name) if strip_labels else str(name).strip()
    if not display_name:
        display_name = "Recipe"
    text = f"{display_name}. Ingredients: {', '.join(ingredients)}."
    if tags is not None:
        text += f" Tags: {', '.join(tags[:15])}."
    return text


def get_splits(n_samples: int, seed: int = RANDOM_SEED):
    """Return deterministic 70/15/15 (train, val, test) index arrays."""
    idx = np.arange(n_samples)
    train_idx, temp_idx = train_test_split(idx, test_size=0.30, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=seed)
    return train_idx, val_idx, test_idx


def fit_label_matrix(df: pd.DataFrame, train_idx: np.ndarray, min_count: int = 50):
    """Fit MultiLabelBinarizer and frequency threshold on train_idx only."""
    mlb = MultiLabelBinarizer()
    Y_train_full = mlb.fit_transform(df.iloc[train_idx]["search_terms"])
    keep = Y_train_full.sum(axis=0) >= min_count
    kept_labels = [str(c) for c in mlb.classes_[keep]]
    Y_all = mlb.transform(df["search_terms"])[:, keep].astype(np.float32)
    return Y_all, kept_labels


def blend_vectors(raw: np.ndarray, learned: np.ndarray, alpha: float) -> np.ndarray:
    """Concatenate [sqrt(alpha)*raw, sqrt(1-alpha)*learned] so dot product blends cosine sims."""
    return np.hstack([np.sqrt(alpha) * raw, np.sqrt(1.0 - alpha) * learned])


def save_model_config(config: dict) -> None:
    ensure_dirs()
    MODEL_CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def load_model_config() -> dict:
    if MODEL_CONFIG_PATH.is_file():
        return json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    return {}


def load_alpha(default: float = 0.5) -> float:
    cfg = load_model_config()
    return float(cfg.get("alpha", default))


def load_base_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def load_projector(weights_path: Path | None = None) -> Projector:
    path = weights_path or (RESULTS_DIR / "taste_projector.pt")
    proj = Projector()
    proj.load_state_dict(torch.load(path, map_location="cpu"))
    proj.eval()
    return proj


def embed_raw(base: SentenceTransformer, text: str) -> np.ndarray:
    return base.encode(text, normalize_embeddings=True)


def embed_pair(base: SentenceTransformer, proj: Projector, text: str) -> tuple[np.ndarray, np.ndarray]:
    v = embed_raw(base, text)
    with torch.no_grad():
        z = proj(torch.tensor(v, dtype=torch.float32).unsqueeze(0)).numpy()[0]
    return v, z


def embed_blended(base: SentenceTransformer, proj: Projector, text: str, alpha: float) -> np.ndarray:
    v, z = embed_pair(base, proj, text)
    return blend_vectors(v, z, alpha)


def find_recipe_index(df: pd.DataFrame, name_part: str) -> int:
    """Return the first index whose name contains name_part (case-insensitive, literal)."""
    mask = df["name"].str.lower().str.contains(name_part.lower(), regex=False, na=False)
    if not mask.any():
        raise ValueError(f"No recipe found containing {name_part!r}")
    return int(mask.idxmax())


def evaluate_retrieval(
    vecs: np.ndarray,
    query_idx: np.ndarray,
    ref_idx: np.ndarray,
    cats: np.ndarray,
    Y: np.ndarray | None = None,
    k: int = 10,
    chunk: int = 1000,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute per-query category match@k and optional label Jaccard@k."""
    ref_vecs = vecs[ref_idx]
    n_q = len(query_idx)
    cat_match = np.zeros(n_q, dtype=np.float64)
    jac = np.zeros(n_q, dtype=np.float64) if Y is not None else None

    for start in range(0, n_q, chunk):
        end = min(start + chunk, n_q)
        q_slice = query_idx[start:end]
        sims = vecs[q_slice] @ ref_vecs.T
        top = np.argsort(-sims, axis=1)[:, :k]
        nb = ref_idx[top]
        cat_match[start:end] = (cats[nb] == cats[q_slice][:, None]).mean(axis=1)
        if Y is not None:
            yt = Y[q_slice]
            yn = Y[nb]
            inter = (yt[:, None, :] * yn).sum(axis=2)
            union = yt.sum(axis=1)[:, None] + yn.sum(axis=2) - inter
            jac[start:end] = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0).mean(axis=1)
    return cat_match, jac
