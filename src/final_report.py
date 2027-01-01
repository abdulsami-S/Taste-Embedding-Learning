import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap

try:
    from src.utils import (
        PRIORITY,
        PROCESSED_DIR,
        RANDOM_SEED,
        RESULTS_DIR,
        blend_vectors,
        ensure_dirs,
        evaluate_retrieval,
        fit_label_matrix,
        get_splits,
        load_alpha,
        main_category,
    )
except ImportError:
    from utils import (
        PRIORITY,
        PROCESSED_DIR,
        RANDOM_SEED,
        RESULTS_DIR,
        blend_vectors,
        ensure_dirs,
        evaluate_retrieval,
        fit_label_matrix,
        get_splits,
        load_alpha,
        main_category,
    )

ensure_dirs()
ALPHA = load_alpha(default=0.5)
print(f"Using alpha={ALPHA} from results/model_config.json")

df = pd.read_pickle(PROCESSED_DIR / "recipes_10k.pkl")
raw = np.load(PROCESSED_DIR / "embeddings_text_A.npy")
learned = np.load(PROCESSED_DIR / "embeddings_taste.npy")
final = blend_vectors(raw, learned, ALPHA)
np.save(PROCESSED_DIR / "embeddings_final.npy", final)

cats = df["search_terms"].apply(main_category).to_numpy(dtype=object)
train_idx, val_idx, test_idx = get_splits(len(df), seed=RANDOM_SEED)
Y, kept_labels = fit_label_matrix(df, train_idx, min_count=50)
print(f"Final evaluation on untouched TEST split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}, labels={len(kept_labels)}")

p = pd.Series(cats[train_idx]).value_counts(normalize=True)
chance = float((p ** 2).sum())

systems = {
    "raw (pretrained)": raw,
    "learned": learned,
    f"blend (raw weight {ALPHA})": final,
}
overall, per_cat = [], {}
for name, vecs in systems.items():
    cat, jac = evaluate_retrieval(vecs, test_idx, train_idx, cats, Y, k=10)
    overall.append({
        "model": name,
        "category_match@10": cat.mean(),
        "jaccard@10": jac.mean(),
    })
    per_cat[name] = pd.Series(cat).groupby(cats[test_idx]).mean()

overall.append({"model": "random (chance)", "category_match@10": chance, "jaccard@10": np.nan})
overall = pd.DataFrame(overall).round(3)
per_cat = pd.DataFrame(per_cat).round(3)
print("\n=== TEST SPLIT RESULTS (single final run) ===")
print(overall.to_string(index=False))
print("\nPer-category match@10 (test split):")
print(per_cat)
overall.to_csv(RESULTS_DIR / "final_results.csv", index=False)
per_cat.to_csv(RESULTS_DIR / "per_category_results.csv")

# ---- Figure 1: per-category comparison ----
ax = per_cat.plot.bar(figsize=(10, 5))
ax.axhline(chance, color="gray", linestyle="--", label="chance")
ax.set_ylabel("category match@10 (test split)")
ax.set_title("Neighbor category match by model (test split)")
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "per_category_comparison.png", dpi=200)
plt.close()

# ---- Figure 2: map of the final embedding space ----
coords = umap.UMAP(
    n_neighbors=15, min_dist=0.1, metric="cosine", random_state=RANDOM_SEED
).fit_transform(final)
plt.figure(figsize=(9, 8))
for c in PRIORITY + ["other"]:
    m = cats == c
    plt.scatter(coords[m, 0], coords[m, 1], s=4, alpha=0.6, label=c)
plt.legend(markerscale=4)
plt.title(f"Final taste embedding (blend, alpha={ALPHA})")
plt.xticks([])
plt.yticks([])
plt.tight_layout()
plt.savefig(RESULTS_DIR / "final_embedding_map.png", dpi=200)
print("saved results figures")
