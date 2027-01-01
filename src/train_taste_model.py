import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:
    from src.projector import Projector
    from src.utils import (
        PROCESSED_DIR,
        RANDOM_SEED,
        RESULTS_DIR,
        ensure_dirs,
        evaluate_retrieval,
        fit_label_matrix,
        get_splits,
        main_category,
    )
except ImportError:
    from projector import Projector
    from utils import (
        PROCESSED_DIR,
        RANDOM_SEED,
        RESULTS_DIR,
        ensure_dirs,
        evaluate_retrieval,
        fit_label_matrix,
        get_splits,
        main_category,
    )

ensure_dirs()
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ---------- Load data ----------
df = pd.read_pickle(PROCESSED_DIR / "recipes_10k.pkl")
X = np.load(PROCESSED_DIR / "embeddings_text_A.npy").astype(np.float32)
cats = df["search_terms"].apply(main_category).to_numpy(dtype=object)

# ---------- Train / validation / test split (70 / 15 / 15) ----------
train_idx, val_idx, _test_idx = get_splits(len(df), seed=RANDOM_SEED)
print(f"Split sizes: train={len(train_idx)}, val={len(val_idx)}, test={len(_test_idx)}")

# Fit multi-hot label vocabulary and >=50 frequency threshold on train ONLY
Y, kept_labels = fit_label_matrix(df, train_idx, min_count=50)
print("Number of label terms used (fit on train):", len(kept_labels))

Xtr = torch.tensor(X[train_idx])
Xval = torch.tensor(X[val_idx])
Ytr = torch.tensor(Y[train_idx])

model = Projector()
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

# ---------- Loss: soft contrastive loss weighted by label overlap ----------
def soft_contrastive_loss(z, y, temp=0.1):
    inter = y @ y.T
    union = y.sum(1, keepdim=True) + y.sum(1, keepdim=True).T - inter
    jac = inter / union.clamp(min=1)                       # label overlap in [0, 1]

    eye = torch.eye(len(z), dtype=torch.bool)
    sim = (z @ z.T / temp).masked_fill(eye, -1e9)
    target = jac.masked_fill(eye, 0)
    target = target / target.sum(1, keepdim=True).clamp(min=1e-8)

    log_prob = F.log_softmax(sim, dim=1)
    return -(target * log_prob).sum(1).mean()

base_cat, base_jac = evaluate_retrieval(X, val_idx, train_idx, cats, Y, k=10)
print(f"Baseline val (raw embeddings): category_match@10={base_cat.mean():.3f}  jaccard@10={base_jac.mean():.3f}")

# ---------- Training (monitor val only; test is untouched) ----------
EPOCHS, BATCH = 30, 256
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Xtr))
    total = 0.0
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]
        if len(b) < 8:
            continue
        loss = soft_contrastive_loss(model(Xtr[b]), Ytr[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()

    if epoch % 5 == 0:
        model.eval()
        with torch.no_grad():
            all_z = model(torch.tensor(X)).numpy()
        v_cat, v_jac = evaluate_retrieval(all_z, val_idx, train_idx, cats, Y, k=10)
        print(f"epoch {epoch:2d}  loss={total:.3f}  val_category_match@10={v_cat.mean():.3f}  val_jaccard@10={v_jac.mean():.3f}")

# ---------- Save ----------
model.eval()
with torch.no_grad():
    all_z = model(torch.tensor(X)).numpy()
np.save(PROCESSED_DIR / "embeddings_taste.npy", all_z)
torch.save(model.state_dict(), RESULTS_DIR / "taste_projector.pt")
print("saved embeddings_taste.npy and taste_projector.pt")
