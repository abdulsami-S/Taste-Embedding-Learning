"""Build a larger, memory-efficient search index from data/raw/recipes.csv.

Keeps data/processed/ (the 10k train/val/test split) and results/ unchanged.
Stores embeddings as float16 in a NumPy memmap-friendly .npy file and metadata
in a compact SQLite database so serving stays fast even on low-RAM machines.
"""

import argparse
import ast
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from src.utils import (
        DATA_RAW_PATH,
        DIETARY_FILTERS,
        PROCESSED_DIR,
        RANDOM_SEED,
        blend_vectors,
        format_recipe_text,
        load_alpha,
        load_base_model,
        load_projector,
    )
except ImportError:
    from utils import (
        DATA_RAW_PATH,
        DIETARY_FILTERS,
        PROCESSED_DIR,
        RANDOM_SEED,
        blend_vectors,
        format_recipe_text,
        load_alpha,
        load_base_model,
        load_projector,
    )

EMBED_DIM = 512  # 384 (all-MiniLM-L6-v2) + 128 (Projector)


def _parse_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    try:
        parsed = ast.literal_eval(str(val))
        return [str(x) for x in parsed] if isinstance(parsed, (list, tuple, set)) else []
    except Exception:
        return []


def _init_db(db_path: Path) -> sqlite3.Connection:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute(
        """
        CREATE TABLE recipes (
            row_idx INTEGER PRIMARY KEY,
            id INTEGER,
            name TEXT NOT NULL,
            name_lower TEXT NOT NULL,
            ingredients_json TEXT NOT NULL,
            search_terms_json TEXT NOT NULL,
            is_vegetarian INTEGER NOT NULL,
            is_vegan INTEGER NOT NULL,
            is_gluten_free INTEGER NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX idx_name_lower ON recipes(name_lower)")
    return conn


def build_index(
    out_dir: Path,
    sample_size: int | None,
    seed: int,
    chunk_size: int,
    batch_size: int,
    raw_csv: Path,
) -> None:
    if not raw_csv.is_file():
        raise FileNotFoundError(
            f"Missing raw dataset at {raw_csv}. Download Food.com recipes CSV from Kaggle first."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "search_index.db"
    emb_path = out_dir / "search_embeddings.npy"
    meta_path = out_dir / "search_index_meta.json"

    t0 = time.time()
    print(f"Reading {raw_csv} ...", flush=True)
    usecols = ["id", "name", "ingredients", "search_terms"]
    df = pd.read_csv(raw_csv, usecols=usecols)
    total_available = len(df)
    print(f"Loaded {total_available:,} rows in {time.time() - t0:.1f}s", flush=True)

    # Drop rows without a usable name
    df["name"] = df["name"].fillna("").astype(str).str.strip()
    df = df[df["name"] != ""].reset_index(drop=True)

    if sample_size is not None and sample_size > 0 and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
        print(f"Sampled {len(df):,} random recipes (seed={seed})", flush=True)
    else:
        print(f"Using full dataset: {len(df):,} recipes", flush=True)

    n = len(df)
    alpha = load_alpha(default=0.5)
    print(f"Loading models (alpha={alpha}) ...", flush=True)
    base = load_base_model()
    proj = load_projector()

    conn = _init_db(db_path)
    emb_mmap = np.lib.format.open_memmap(
        str(emb_path), mode="w+", dtype=np.float16, shape=(n, EMBED_DIM)
    )

    t_enc = time.time()
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = df.iloc[start:end]

        texts = []
        db_rows = []
        for offset, (_, row) in enumerate(chunk.iterrows()):
            ridx = start + offset
            name = row["name"]
            ingredients = _parse_list(row["ingredients"])
            search_terms = sorted(set(_parse_list(row["search_terms"])))
            term_set = set(search_terms)
            texts.append(format_recipe_text(name, ingredients, strip_labels=True))
            db_rows.append((
                ridx,
                int(row["id"]) if pd.notna(row["id"]) else None,
                name,
                name.lower(),
                json.dumps(ingredients, ensure_ascii=False),
                json.dumps(search_terms, ensure_ascii=False),
                1 if "vegetarian" in term_set else 0,
                1 if "vegan" in term_set else 0,
                1 if "gluten-free" in term_set else 0,
            ))

        raw_vecs = base.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).astype(np.float32)
        with torch.no_grad():
            learned_vecs = proj(torch.from_numpy(raw_vecs)).numpy().astype(np.float32)
        blended = blend_vectors(raw_vecs, learned_vecs, alpha).astype(np.float16)
        emb_mmap[start:end] = blended
        emb_mmap.flush()

        conn.executemany(
            """
            INSERT INTO recipes (
                row_idx, id, name, name_lower, ingredients_json, search_terms_json,
                is_vegetarian, is_vegan, is_gluten_free
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            db_rows,
        )
        conn.commit()

        elapsed = time.time() - t_enc
        rate = end / max(elapsed, 1e-6)
        eta = (n - end) / max(rate, 1e-6)
        print(
            f"  Indexed {end:,}/{n:,} ({100 * end / n:.1f}%)  "
            f"{rate:.1f} rec/s  elapsed={elapsed / 60:.1f}m  eta={eta / 60:.1f}m",
            flush=True,
        )

    conn.execute("CREATE INDEX idx_diet_veg ON recipes(is_vegetarian)")
    conn.execute("CREATE INDEX idx_diet_vegan ON recipes(is_vegan)")
    conn.execute("CREATE INDEX idx_diet_gf ON recipes(is_gluten_free)")
    conn.commit()
    conn.close()
    del emb_mmap

    meta = {
        "num_recipes": n,
        "total_raw_rows": total_available,
        "sample_size": sample_size if (sample_size and sample_size < total_available) else None,
        "seed": seed,
        "alpha": alpha,
        "embedding_dim": EMBED_DIM,
        "dtype": "float16",
        "dietary_filters": list(DIETARY_FILTERS),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    emb_mb = emb_path.stat().st_size / (1024 * 1024)
    db_mb = db_path.stat().st_size / (1024 * 1024)
    print(
        f"\nDone in {(time.time() - t0) / 60:.1f}m: "
        f"{n:,} recipes -> {emb_path} ({emb_mb:.1f} MB), {db_path} ({db_mb:.1f} MB)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build larger Food.com search index.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROCESSED_DIR / "search_index",
        help="Output directory for search_embeddings.npy and search_index.db",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=100000,
        help="Random sample size (use 0 for the full dataset).",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--raw-csv", type=Path, default=DATA_RAW_PATH)
    args = parser.parse_args()

    sample_size = None if args.sample <= 0 else args.sample
    build_index(
        out_dir=args.out_dir,
        sample_size=sample_size,
        seed=args.seed,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        raw_csv=args.raw_csv,
    )


if __name__ == "__main__":
    main()
