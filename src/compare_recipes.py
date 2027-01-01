import numpy as np
import pandas as pd

try:
    from src.utils import (
        PROCESSED_DIR,
        embed_raw,
        find_recipe_index,
        format_recipe_text,
        load_base_model,
    )
except ImportError:
    from utils import (
        PROCESSED_DIR,
        embed_raw,
        find_recipe_index,
        format_recipe_text,
        load_base_model,
    )

df = pd.read_pickle(PROCESSED_DIR / "recipes_10k.pkl")
vectors = np.load(PROCESSED_DIR / "embeddings_text_A.npy")
model = load_base_model()

def similarity(a, b):
    return float(np.dot(a, b))   # cosine similarity, since vectors are normalized

# Recipes not in the dataset, formatted the same way as text_A
dosa = embed_raw(model, format_recipe_text("Dosa", ["rice", "urad dal", "fenugreek seeds", "salt", "oil"]))
chicken_burger = embed_raw(
    model,
    format_recipe_text(
        "Chicken burger",
        ["chicken patty", "burger bun", "lettuce", "tomato", "mayonnaise", "onion"],
    ),
)

burger = vectors[find_recipe_index(df, "burger")]
cake = vectors[find_recipe_index(df, "chocolate cake")]
pizza = vectors[find_recipe_index(df, "pizza")]

pairs = {
    "burger vs chicken burger": similarity(burger, chicken_burger),
    "burger vs pizza": similarity(burger, pizza),
    "burger vs cake": similarity(burger, cake),
    "burger vs dosa": similarity(burger, dosa),
}
for k, v in pairs.items():
    print(f"{k:28s} {v:.3f}")

def top_k(query_vec, k=5):
    scores = vectors @ query_vec
    best = np.argsort(-scores)[:k]
    for i in best:
        print(f"{scores[i]:.3f}  {df['name'].iloc[i]}")

print("\nClosest to the burger recipe:")
top_k(burger)
print("\nClosest to dosa:")
top_k(dosa)
