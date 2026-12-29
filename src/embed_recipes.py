from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_NAME = "all-MiniLM-L6-v2"

df = pd.read_pickle(PROCESSED_DIR / "recipes_10k.pkl")
model = SentenceTransformer(MODEL_NAME)

for version in ["text_A", "text_B"]:
    vectors = model.encode(
        df[version].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,   # makes cosine similarity a simple dot product
    )
    np.save(PROCESSED_DIR / f"embeddings_{version}.npy", vectors)
    print(version, vectors.shape)