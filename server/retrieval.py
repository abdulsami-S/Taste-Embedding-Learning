import numpy as np
import pandas as pd

from src.utils import (
    DIETARY_FILTERS,
    PROCESSED_DIR,
    RESULTS_DIR,
    embed_blended,
    format_recipe_text,
    load_alpha,
    load_base_model,
    load_projector,
    strip_label_words,
)

alpha = 0.5
df = None
final = None
base = None
proj = None
_term_sets = None


def load_all() -> None:
    global alpha, df, final, base, proj, _term_sets
    recipes_path = PROCESSED_DIR / "recipes_10k.pkl"
    embeddings_path = PROCESSED_DIR / "embeddings_final.npy"
    weights_path = RESULTS_DIR / "taste_projector.pt"

    missing = [p for p in (recipes_path, embeddings_path, weights_path) if not p.is_file()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing processed files ({missing_str}). Run: python src/setup_data.py"
        )

    alpha = load_alpha(default=0.5)
    df = pd.read_pickle(recipes_path)
    final = np.load(embeddings_path)
    _term_sets = df["search_terms"].apply(set).tolist()
    base = load_base_model()
    proj = load_projector(weights_path)


def embed_text(text: str) -> np.ndarray:
    cleaned = strip_label_words(text) or text.strip()
    return embed_blended(base, proj, cleaned, alpha)


def embed_recipe(name: str, ingredients: list[str]) -> np.ndarray:
    text = format_recipe_text(name, ingredients, strip_labels=True)
    return embed_blended(base, proj, text, alpha)


def top_k(
    query_vec: np.ndarray,
    k: int,
    required_terms: list[str] | None = None,
) -> list[dict]:
    k = max(1, min(k, 10))
    scores = final @ query_vec

    allowed = [t for t in (required_terms or []) if t in DIETARY_FILTERS]
    if allowed:
        req_set = set(allowed)
        candidate_indices = [i for i, ts in enumerate(_term_sets) if req_set.issubset(ts)]
        if not candidate_indices:
            return []
        cand_arr = np.array(candidate_indices, dtype=np.int64)
        order = np.argsort(-scores[cand_arr])[:k]
        top_indices = cand_arr[order]
    else:
        top_indices = np.argsort(-scores)[:k]

    results = []
    for i in top_indices:
        row = df.iloc[int(i)]
        results.append({
            "id": int(row["id"]) if "id" in row else None,
            "name": str(row["name"]),
            "ingredients": list(row["ingredients"]),
            "search_terms": sorted(list(row["search_terms"])) if "search_terms" in row else [],
            "score": round(float(scores[int(i)]), 3),
        })
    return results


def get_recipe_count() -> int:
    return len(df) if df is not None else 0
