import numpy as np
import pandas as pd

try:
    from src.utils import PROCESSED_DIR, ensure_dirs, load_base_model
except ImportError:
    from utils import PROCESSED_DIR, ensure_dirs, load_base_model

ensure_dirs()
df = pd.read_pickle(PROCESSED_DIR / "recipes_10k.pkl")
model = load_base_model()

for version in ["text_A", "text_B"]:
    vectors = model.encode(
        df[version].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,   # makes cosine similarity a simple dot product
    )
    np.save(PROCESSED_DIR / f"embeddings_{version}.npy", vectors)
    print(version, vectors.shape)
