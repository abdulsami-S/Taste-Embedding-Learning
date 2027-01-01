import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap

try:
    from src.utils import PRIORITY, PROCESSED_DIR, RANDOM_SEED, RESULTS_DIR, ensure_dirs, main_category
except ImportError:
    from utils import PRIORITY, PROCESSED_DIR, RANDOM_SEED, RESULTS_DIR, ensure_dirs, main_category

ensure_dirs()
df = pd.read_pickle(PROCESSED_DIR / "recipes_10k.pkl")
df["category"] = df["search_terms"].apply(main_category)
print(df["category"].value_counts())

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

for ax, version in zip(axes, ["text_A", "text_B"]):
    vectors = np.load(PROCESSED_DIR / f"embeddings_{version}.npy")
    coords = umap.UMAP(
        n_neighbors=15, min_dist=0.1, metric="cosine", random_state=RANDOM_SEED
    ).fit_transform(vectors)

    for cat in PRIORITY + ["other"]:
        mask = (df["category"] == cat).values
        ax.scatter(coords[mask, 0], coords[mask, 1], s=4, alpha=0.6, label=cat)

    ax.set_title(f"Recipe embeddings ({version})")
    ax.set_xticks([])
    ax.set_yticks([])

axes[0].legend(markerscale=4, loc="best")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "embedding_map.png", dpi=200)
print("saved results/embedding_map.png")
