import numpy as np
import pandas as pd

try:
    from src.utils import (
        PROCESSED_DIR,
        RESULTS_DIR,
        embed_pair,
        ensure_dirs,
        find_recipe_index,
        format_recipe_text,
        load_base_model,
        load_projector,
    )
except ImportError:
    from utils import (
        PROCESSED_DIR,
        RESULTS_DIR,
        embed_pair,
        ensure_dirs,
        find_recipe_index,
        format_recipe_text,
        load_base_model,
        load_projector,
    )

ensure_dirs()
df = pd.read_pickle(PROCESSED_DIR / "recipes_10k.pkl")
raw = np.load(PROCESSED_DIR / "embeddings_text_A.npy")
learned = np.load(PROCESSED_DIR / "embeddings_taste.npy")

base = load_base_model()
proj = load_projector()

dosa_raw, dosa_z = embed_pair(
    base, proj, format_recipe_text("Dosa", ["rice", "urad dal", "fenugreek seeds", "salt", "oil"])
)
cb_raw, cb_z = embed_pair(
    base,
    proj,
    format_recipe_text(
        "Chicken burger",
        ["chicken patty", "burger bun", "lettuce", "tomato", "mayonnaise", "onion"],
    ),
)

i_burger = find_recipe_index(df, "burger")
i_pizza = find_recipe_index(df, "pizza")
i_cake = find_recipe_index(df, "chocolate cake")

rows = [
    ("burger vs chicken burger", raw[i_burger] @ cb_raw, learned[i_burger] @ cb_z),
    ("burger vs pizza", raw[i_burger] @ raw[i_pizza], learned[i_burger] @ learned[i_pizza]),
    ("burger vs dosa", raw[i_burger] @ dosa_raw, learned[i_burger] @ dosa_z),
    ("burger vs cake", raw[i_burger] @ raw[i_cake], learned[i_burger] @ learned[i_cake]),
]
table = pd.DataFrame(rows, columns=["pair", "raw_similarity", "learned_similarity"]).round(3)
print(table.to_string(index=False))
table.to_csv(RESULTS_DIR / "burger_dosa_comparison.csv", index=False)

def top_k(vectors, q, k=5):
    scores = vectors @ q
    for i in np.argsort(-scores)[:k]:
        print(f"  {scores[i]:.3f}  {df['name'].iloc[i]}")

print("\nNearest to dosa (raw):"); top_k(raw, dosa_raw)
print("\nNearest to dosa (learned):"); top_k(learned, dosa_z)
print("\nNearest to chicken burger (raw):"); top_k(raw, cb_raw)
print("\nNearest to chicken burger (learned):"); top_k(learned, cb_z)
