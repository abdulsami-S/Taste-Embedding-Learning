"""Build a text-only SQLite lookup database over the full data/raw/recipes.csv.

No embeddings are computed for all rows; this database is used solely for fast
generic recipe-name lookup and dietary-flag filtering at query time.
"""

import argparse
import ast
import json
import sqlite3
import time
from pathlib import Path

import pandas as pd

try:
    from src.utils import DATA_RAW_PATH, PROCESSED_DIR
except ImportError:
    from utils import DATA_RAW_PATH, PROCESSED_DIR


def _parse_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    try:
        parsed = ast.literal_eval(str(val))
        return [str(x) for x in parsed] if isinstance(parsed, (list, tuple, set)) else []
    except Exception:
        return []


def build_lookup(raw_csv: Path, out_db: Path, chunk_size: int = 25000) -> int:
    if not raw_csv.is_file():
        raise FileNotFoundError(f"Missing raw dataset at {raw_csv}")

    out_db.parent.mkdir(parents=True, exist_ok=True)
    if out_db.exists():
        out_db.unlink()

    t0 = time.time()
    conn = sqlite3.connect(str(out_db))
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute(
        """
        CREATE TABLE recipes (
            id INTEGER,
            name TEXT NOT NULL,
            name_lower TEXT NOT NULL,
            ingredients_json TEXT NOT NULL,
            ingredient_count INTEGER NOT NULL,
            search_terms_json TEXT NOT NULL,
            is_vegetarian INTEGER NOT NULL,
            is_vegan INTEGER NOT NULL,
            is_gluten_free INTEGER NOT NULL
        )
        """
    )

    total = 0
    for chunk in pd.read_csv(
        raw_csv,
        usecols=["id", "name", "ingredients", "search_terms"],
        chunksize=chunk_size,
    ):
        rows = []
        for _, row in chunk.iterrows():
            name = str(row["name"]).strip() if pd.notna(row["name"]) else ""
            if not name:
                continue
            ingredients = _parse_list(row["ingredients"])
            search_terms = sorted(set(_parse_list(row["search_terms"])))
            term_set = set(search_terms)
            rows.append((
                int(row["id"]) if pd.notna(row["id"]) else None,
                name,
                name.lower(),
                json.dumps(ingredients, ensure_ascii=False),
                len(ingredients),
                json.dumps(search_terms, ensure_ascii=False),
                1 if "vegetarian" in term_set else 0,
                1 if "vegan" in term_set else 0,
                1 if "gluten-free" in term_set else 0,
            ))
        conn.executemany(
            """
            INSERT INTO recipes (
                id, name, name_lower, ingredients_json, ingredient_count,
                search_terms_json, is_vegetarian, is_vegan, is_gluten_free
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        total += len(rows)
        print(f"  Loaded {total:,} rows ({time.time() - t0:.1f}s)", flush=True)

    print("Creating indexes ...", flush=True)
    conn.execute("CREATE INDEX idx_name_lower ON recipes(name_lower)")
    conn.execute("CREATE INDEX idx_diet_veg ON recipes(is_vegetarian)")
    conn.execute("CREATE INDEX idx_diet_vegan ON recipes(is_vegan)")
    conn.execute("CREATE INDEX idx_diet_gf ON recipes(is_gluten_free)")
    conn.commit()
    conn.close()

    size_mb = out_db.stat().st_size / (1024 * 1024)
    print(f"Done in {time.time() - t0:.1f}s: {total:,} recipes -> {out_db} ({size_mb:.1f} MB)")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Build text-only SQLite lookup over full raw CSV.")
    parser.add_argument("--raw-csv", type=Path, default=DATA_RAW_PATH)
    parser.add_argument(
        "--out-db",
        type=Path,
        default=PROCESSED_DIR / "search_index" / "full_lookup.db",
    )
    parser.add_argument("--chunk-size", type=int, default=25000)
    args = parser.parse_args()
    build_lookup(args.raw_csv, args.out_db, args.chunk_size)


if __name__ == "__main__":
    main()
