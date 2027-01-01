import numpy as np
import pandas as pd

try:
    from src.utils import (
        PROCESSED_DIR,
        RANDOM_SEED,
        RESULTS_DIR,
        blend_vectors,
        embed_pair,
        ensure_dirs,
        evaluate_retrieval,
        find_recipe_index,
        fit_label_matrix,
        format_recipe_text,
        get_splits,
        load_base_model,
        load_projector,
        main_category,
        save_model_config,
    )
except ImportError:
    from utils import (
        PROCESSED_DIR,
        RANDOM_SEED,
        RESULTS_DIR,
        blend_vectors,
        embed_pair,
        ensure_dirs,
        evaluate_retrieval,
        find_recipe_index,
        fit_label_matrix,
        format_recipe_text,
        get_splits,
        load_base_model,
        load_projector,
        main_category,
        save_model_config,
    )

ensure_dirs()
df = pd.read_pickle(PROCESSED_DIR / "recipes_10k.pkl")
raw = np.load(PROCESSED_DIR / "embeddings_text_A.npy")
learned = np.load(PROCESSED_DIR / "embeddings_taste.npy")

cats = df["search_terms"].apply(main_category).to_numpy(dtype=object)
train_idx, val_idx, _test_idx = get_splits(len(df), seed=RANDOM_SEED)
Y, kept_labels = fit_label_matrix(df, train_idx, min_count=50)

# ---- Qualitative check dishes (reported only; NOT used to choose alpha) ----
base = load_base_model()
proj = load_projector()

dosa = embed_pair(
    base, proj, format_recipe_text("Dosa", ["rice", "urad dal", "fenugreek seeds", "salt", "oil"])
)
cb = embed_pair(
    base,
    proj,
    format_recipe_text(
        "Chicken burger",
        ["chicken patty", "burger bun", "lettuce", "tomato", "mayonnaise", "onion"],
    ),
)

ib = find_recipe_index(df, "burger")
ip = find_recipe_index(df, "pizza")
ic = find_recipe_index(df, "chocolate cake")

rows = []
best_key = None
chosen_alpha = None
chosen_val_metrics = None

for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
    vecs = blend_vectors(raw, learned, a)
    cat_match, jac = evaluate_retrieval(vecs, val_idx, train_idx, cats, Y, k=10)
    cm = float(cat_match.mean())
    jc = float(jac.mean())

    b = vecs[ib]
    s_cb = float(b @ blend_vectors(*cb, a))
    s_pz = float(b @ vecs[ip])
    s_ds = float(b @ blend_vectors(*dosa, a))
    s_ck = float(b @ vecs[ic])
    order_ok = (s_cb > s_ds) and (s_pz > s_ds) and (s_ds > s_ck)

    rows.append({
        "raw_weight": a,
        "val_category_match@10": cm,
        "val_jaccard@10": jc,
        "burger~chicken_burger": s_cb,
        "burger~pizza": s_pz,
        "burger~dosa": s_ds,
        "burger~cake": s_ck,
        "order_ok": order_ok,
    })

    # Choose alpha strictly by val category_match@10 (val jaccard@10 breaks ties)
    key = (cm, jc)
    if best_key is None or key > best_key:
        best_key = key
        chosen_alpha = a
        chosen_val_metrics = {"val_category_match@10": round(cm, 6), "val_jaccard@10": round(jc, 6)}

out = pd.DataFrame(rows).round(3)
print("Validation sweep (70/15/15 split; alpha chosen by val category_match@10, Jaccard breaks ties):")
print(out.to_string(index=False))
print(f"\nChosen alpha = {chosen_alpha} (val metrics: {chosen_val_metrics})")
out.to_csv(RESULTS_DIR / "blend_sweep.csv", index=False)

save_model_config({
    "alpha": chosen_alpha,
    "split": {"train": len(train_idx), "val": len(val_idx), "test": len(_test_idx), "seed": RANDOM_SEED},
    "num_train_labels": len(kept_labels),
    "selection_criterion": "val_category_match@10 (tie-break: val_jaccard@10)",
    "strip_category_words": True,
    "val_metrics": chosen_val_metrics,
})
print(f"saved {RESULTS_DIR / 'model_config.json'}")
