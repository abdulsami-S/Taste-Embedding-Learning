import html
import json
import os
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.utils import (
    DIETARY_FILTERS,
    PROCESSED_DIR,
    RESULTS_DIR,
    blend_vectors,
    embed_blended,
    format_recipe_text,
    load_alpha,
    load_base_model,
    load_projector,
    strip_label_words,
)

CHUNK_SIZE = 20000
MAX_LOOKUP_MATCHES = 20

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
_lookup_db_path: Path | None = None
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


def _resolve_lookup_db(idx_dir: Path) -> Path | None:
    env_db = os.getenv("LOOKUP_DB", "").strip()
    if env_db:
        cand = Path(env_db)
        if cand.is_file():
            return cand
    for cand in (idx_dir / "full_lookup.db", PROCESSED_DIR / "search_index" / "full_lookup.db"):
        if cand.is_file():
            return cand
    return None


def load_all() -> None:
    global alpha, base, proj, _db_path, _lookup_db_path, _emb_mmap, _index_count, df, final, _term_sets

    weights_path = RESULTS_DIR / "taste_projector.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Missing model weights ({weights_path}). Run: python src/setup_data.py"
        )

    alpha = load_alpha(default=0.5)
    base = load_base_model()
    proj = load_projector(weights_path)

    idx_dir = _resolve_index_dir()
    _lookup_db_path = _resolve_lookup_db(idx_dir)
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


def _connect_db(path: Path | None = None) -> sqlite3.Connection:
    target = path or _db_path
    return sqlite3.connect(f"file:{target}?mode=ro", uri=True)


def get_lookup_count() -> int:
    if _lookup_db_path is not None:
        conn = _connect_db(_lookup_db_path)
        try:
            return int(conn.execute("SELECT COUNT(*) FROM recipes").fetchone()[0])
        finally:
            conn.close()
    return _index_count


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
            "name": html.unescape(str(r[2])),
            "ingredients": json.loads(r[3]),
            "search_terms": json.loads(r[4]),
            "score": round(float(scores[int(r[0])]), 3),
        }
        for r in rows
    }
    return [by_idx[int(i)] for i in indices if int(i) in by_idx]


def canonical_name(name: str) -> str:
    """One generic near-duplicate rule: lowercase, strip punctuation/possessives, singularize tokens."""
    s = str(name or "").lower()
    s = re.sub(r"['’]s\b", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    tokens = []
    for tok in s.split():
        if len(tok) > 4 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 4 and tok.endswith(("shes", "ches", "xes", "ses", "zes")):
            tok = tok[:-2]
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            tok = tok[:-1]
        tokens.append(tok)
    return " ".join(tokens)


def _rank_name_matches(query_lower: str, candidates: list[dict], limit: int) -> list[dict]:
    """Generic word-boundary name match: prefer exact match, then shorter name, then alpha."""
    pattern = re.compile(rf"(?<!\w){re.escape(query_lower)}(?!\w)", flags=re.IGNORECASE)
    filtered = [c for c in candidates if pattern.search(c["name"])]
    filtered.sort(
        key=lambda c: (
            0 if c["name"].strip().lower() == query_lower else 1,
            len(c["name"]),
            c["name"].lower(),
        )
    )
    return filtered[:limit]


def lookup_recipes_by_name(
    dish_name: str,
    required_terms: list[str] | None = None,
    limit: int = MAX_LOOKUP_MATCHES,
) -> tuple[list[dict], bool]:
    """Find up to `limit` matching recipes by name using one generic word-boundary method.

    Prefers the full-CSV lookup DB when available, then the search index DB, then the 10k DataFrame.
    Returns (matches_list, satisfies_required_terms).
    """
    q = (dish_name or "").strip().lower()
    if not q:
        return [], False

    allowed = [t for t in (required_terms or []) if t in DIETARY_FILTERS]
    db_target = _lookup_db_path or _db_path

    def _search_once(filters: list[str]) -> list[dict]:
        if db_target is not None:
            clauses = ["name_lower LIKE ?"]
            params: list = [f"%{q}%"]
            for t in filters:
                clauses.append(f"{_DIET_COLUMN[t]} = 1")
            where = " AND ".join(clauses)
            conn = _connect_db(db_target)
            try:
                rows = conn.execute(
                    f"""
                    SELECT id, name, ingredients_json, search_terms_json
                    FROM recipes
                    WHERE {where}
                    """,
                    params,
                ).fetchall()
            finally:
                conn.close()
            candidates = [
                {
                    "id": int(r[0]) if r[0] is not None else None,
                    "name": html.unescape(str(r[1])),
                    "ingredients": json.loads(r[2]),
                    "search_terms": json.loads(r[3]),
                    "score": 1.0,
                }
                for r in rows
            ]
            return _rank_name_matches(q, candidates, limit)

        req_set = set(filters)
        candidates = []
        for idx in range(len(df)):
            if req_set and not req_set.issubset(_term_sets[idx]):
                continue
            name = html.unescape(str(df.iloc[idx]["name"]))
            if q in name.lower():
                candidates.append({
                    "id": int(df.iloc[idx]["id"]) if "id" in df.columns else None,
                    "name": name,
                    "ingredients": list(df.iloc[idx]["ingredients"]),
                    "search_terms": sorted(list(df.iloc[idx]["search_terms"])) if "search_terms" in df.columns else [],
                    "score": 1.0,
                })
        return _rank_name_matches(q, candidates, limit)

    if allowed:
        matches = _search_once(allowed)
        if matches:
            return matches, True
        fallback = _search_once([])
        return fallback, False

    matches = _search_once([])
    return matches, bool(matches)


def embed_text(text: str) -> np.ndarray:
    cleaned = strip_label_words(text) or text.strip()
    return embed_blended(base, proj, cleaned, alpha)


def embed_recipe(name: str, ingredients: list[str]) -> np.ndarray:
    text = format_recipe_text(name, ingredients, strip_labels=True)
    return embed_blended(base, proj, text, alpha)


def embed_recipes_mean(recipes: list[dict]) -> np.ndarray:
    """Embed up to len(recipes) recipes, average their blended vectors, and L2-normalize."""
    texts = [
        format_recipe_text(r["name"], r["ingredients"], strip_labels=True)
        for r in recipes
    ]
    raw_vecs = base.encode(texts, normalize_embeddings=True).astype(np.float32)
    with torch.no_grad():
        learned_vecs = proj(torch.from_numpy(raw_vecs)).numpy().astype(np.float32)
    blended = blend_vectors(raw_vecs, learned_vecs, alpha)
    avg = blended.mean(axis=0)
    norm = float(np.linalg.norm(avg))
    if norm > 0.0:
        avg = avg / norm
    return avg


def _select_distinct(
    candidates: list[dict],
    k: int,
    exclude_ids: set[int],
    exclude_names: set[str],
) -> list[dict]:
    selected = []
    seen_canon = set(exclude_names)
    for item in candidates:
        if item.get("id") is not None and item["id"] in exclude_ids:
            continue
        cn = canonical_name(item["name"])
        if cn and cn in seen_canon:
            continue
        if cn:
            seen_canon.add(cn)
        selected.append(item)
        if len(selected) >= k:
            break
    return selected


def _top_k_sqlite(
    query_vec: np.ndarray,
    pool_k: int,
    allowed_filters: list[str],
) -> list[dict]:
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
        take = min(pool_k, len(all_scores))
        part = np.argpartition(-all_scores, take - 1)[:take]
        top_local = part[np.argsort(-all_scores[part])]
        top_indices = [int(cand[i]) for i in top_local]
        score_map = {int(cand[i]): float(all_scores[i]) for i in top_local}
        return _fetch_sqlite_recipes(top_indices, score_map)

    best_indices = np.empty(0, dtype=np.int64)
    best_scores = np.empty(0, dtype=np.float32)
    for start in range(0, _index_count, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, _index_count)
        vecs = np.asarray(_emb_mmap[start:end], dtype=np.float32)
        chunk_scores = vecs @ q
        take = min(pool_k, len(chunk_scores))
        part = np.argpartition(-chunk_scores, take - 1)[:take]
        cand_idx = part + start
        cand_sc = chunk_scores[part]

        merged_idx = np.concatenate([best_indices, cand_idx])
        merged_sc = np.concatenate([best_scores, cand_sc])
        order = np.argsort(-merged_sc)[:pool_k]
        best_indices = merged_idx[order]
        best_scores = merged_sc[order]

    score_map = {int(i): float(s) for i, s in zip(best_indices, best_scores)}
    return _fetch_sqlite_recipes([int(i) for i in best_indices], score_map)


def top_k(
    query_vec: np.ndarray,
    k: int,
    required_terms: list[str] | None = None,
    exclude_ids: set[int] | None = None,
    exclude_names: list[str] | None = None,
    dedupe_names: bool = True,
) -> list[dict]:
    k = max(1, min(k, 10))
    allowed = [t for t in (required_terms or []) if t in DIETARY_FILTERS]
    ex_ids = {int(i) for i in (exclude_ids or set()) if i is not None}
    ex_canon = {canonical_name(n) for n in (exclude_names or []) if n} if dedupe_names else set()
    pool_k = max(k * 30, 150) if (dedupe_names or ex_ids) else k

    if _db_path is not None and _emb_mmap is not None:
        raw_candidates = _top_k_sqlite(query_vec, min(pool_k, _index_count), allowed)
        if dedupe_names or ex_ids:
            return _select_distinct(raw_candidates, k, ex_ids, ex_canon)
        return raw_candidates[:k]

    scores = final @ query_vec
    if allowed:
        req_set = set(allowed)
        candidate_indices = [i for i, ts in enumerate(_term_sets) if req_set.issubset(ts)]
        if not candidate_indices:
            return []
        cand_arr = np.array(candidate_indices, dtype=np.int64)
        order = np.argsort(-scores[cand_arr])[: min(pool_k, len(cand_arr))]
        top_indices = cand_arr[order]
    else:
        top_indices = np.argsort(-scores)[: min(pool_k, len(scores))]

    results = []
    for i in top_indices:
        row = df.iloc[int(i)]
        results.append({
            "id": int(row["id"]) if "id" in row else None,
            "name": html.unescape(str(row["name"])),
            "ingredients": list(row["ingredients"]),
            "search_terms": sorted(list(row["search_terms"])) if "search_terms" in row else [],
            "score": round(float(scores[int(i)]), 3),
        })
    if dedupe_names or ex_ids:
        return _select_distinct(results, k, ex_ids, ex_canon)
    return results[:k]


def get_recipe_count() -> int:
    return _index_count
