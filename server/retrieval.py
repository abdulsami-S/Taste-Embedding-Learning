import json
import os
import sqlite3
from pathlib import Path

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

CHUNK_SIZE = 20000

_DIET_COLUMN = {
    "vegetarian": "is_vegetarian",
    "vegan": "is_vegan",
    "gluten-free": "is_gluten_free",
}

alpha = 0.5
base = None
proj = None

# Large SQLite + memmap index state
_db_path: Path | None = None
_emb_mmap: np.ndarray | None = None
_index_count: int = 0

# Fallback 10k pickle + npy state
df = None
final = None
_term_sets = None


def _resolve_index_dir() -> Path:
    env_dir = os.getenv("INDEX_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return PROCESSED_DIR / "search_index"


def load_all() -> None:
    global alpha, base, proj, _db_path, _emb_mmap, _index_count, df, final, _term_sets

    weights_path = RESULTS_DIR / "taste_projector.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Missing model weights ({weights_path}). Run: python src/setup_data.py"
        )

    alpha = load_alpha(default=0.5)
    base = load_base_model()
    proj = load_projector(weights_path)

    # Prefer the larger SQLite + memmap search index if available
    idx_dir = _resolve_index_dir()
    db_candidate = idx_dir / "search_index.db"
    emb_candidate = idx_dir / "search_embeddings.npy"
    if db_candidate.is_file() and emb_candidate.is_file():
        _db_path = db_candidate
        _emb_mmap = np.load(str(emb_candidate), mmap_mode="r")
        _index_count = int(_emb_mmap.shape[0])
        meta_path = idx_dir / "search_index_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "alpha" in meta:
                alpha = float(meta["alpha"])
        df = None
        final = None
        _term_sets = None
        return

    # Fallback to 10k processed files
    recipes_path = PROCESSED_DIR / "recipes_10k.pkl"
    embeddings_path = PROCESSED_DIR / "embeddings_final.npy"
    missing = [p for p in (recipes_path, embeddings_path) if not p.is_file()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing processed files ({missing_str}). "
            "Run: python src/setup_data.py (or set INDEX_DIR to a built search index)."
        )

    _db_path = None
    _emb_mmap = None
    df = pd.read_pickle(recipes_path)
    final = np.load(embeddings_path)
    _term_sets = df["search_terms"].apply(set).tolist()
    _index_count = len(df)


def _connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{_db_path}?mode=ro", uri=True)
    return conn


def _fetch_sqlite_recipes(indices: list[int], scores: dict[int, float]) -> list[dict]:
    if not indices:
        return []
    placeholders = ",".join("?" for _ in indices)
    conn = _connect_db()
    try:
        rows = conn.execute(
            f"""
            SELECT row_idx, id, name, ingredients_json, search_terms_json
            FROM recipes
            WHERE row_idx IN ({placeholders})
            """,
            [int(i) for i in indices],
        ).fetchall()
    finally:
        conn.close()

    by_idx = {
        int(r[0]): {
            "id": int(r[1]) if r[1] is not None else None,
            "name": str(r[2]),
            "ingredients": json.loads(r[3]),
            "search_terms": json.loads(r[4]),
            "score": round(float(scores[int(r[0])]), 3),
        }
        for r in rows
    }
    return [by_idx[int(i)] for i in indices if int(i) in by_idx]


def embed_text(text: str) -> np.ndarray:
    cleaned = strip_label_words(text) or text.strip()
    return embed_blended(base, proj, cleaned, alpha)


def embed_recipe(name: str, ingredients: list[str]) -> np.ndarray:
    text = format_recipe_text(name, ingredients, strip_labels=True)
    return embed_blended(base, proj, text, alpha)


def _top_k_sqlite(query_vec: np.ndarray, k: int, allowed_filters: list[str]) -> list[dict]:
    q = np.asarray(query_vec, dtype=np.float32)

    if allowed_filters:
        where = " AND ".join(f"{_DIET_COLUMN[t]} = 1" for t in allowed_filters)
        conn = _connect_db()
        try:
            cand = np.array(
                [r[0] for r in conn.execute(f"SELECT row_idx FROM recipes WHERE {where}").fetchall()],
                dtype=np.int64,
            )
        finally:
            conn.close()
        if len(cand) == 0:
            return []

        all_scores = np.empty(len(cand), dtype=np.float32)
        for start in range(0, len(cand), CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, len(cand))
            vecs = np.asarray(_emb_mmap[cand[start:end]], dtype=np.float32)
            all_scores[start:end] = vecs @ q
        top_local = np.argsort(-all_scores)[:k]
        top_indices = [int(cand[i]) for i in top_local]
        score_map = {int(cand[i]): float(all_scores[i]) for i in top_local}
        return _fetch_sqlite_recipes(top_indices, score_map)

    # Unfiltered chunked scan over memmap
    best_indices = np.empty(0, dtype=np.int64)
    best_scores = np.empty(0, dtype=np.float32)
    for start in range(0, _index_count, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, _index_count)
        vecs = np.asarray(_emb_mmap[start:end], dtype=np.float32)
        chunk_scores = vecs @ q
        take = min(k, len(chunk_scores))
        part = np.argpartition(-chunk_scores, take - 1)[:take]
        cand_idx = part + start
        cand_sc = chunk_scores[part]

        merged_idx = np.concatenate([best_indices, cand_idx])
        merged_sc = np.concatenate([best_scores, cand_sc])
        order = np.argsort(-merged_sc)[:k]
        best_indices = merged_idx[order]
        best_scores = merged_sc[order]

    score_map = {int(i): float(s) for i, s in zip(best_indices, best_scores)}
    return _fetch_sqlite_recipes([int(i) for i in best_indices], score_map)


def top_k(
    query_vec: np.ndarray,
    k: int,
    required_terms: list[str] | None = None,
) -> list[dict]:
    k = max(1, min(k, 10))
    allowed = [t for t in (required_terms or []) if t in DIETARY_FILTERS]

    if _db_path is not None and _emb_mmap is not None:
        return _top_k_sqlite(query_vec, k, allowed)

    scores = final @ query_vec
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
    return _index_count
