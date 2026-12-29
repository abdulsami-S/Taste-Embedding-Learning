import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
try:
    from src.projector import Projector
except ImportError:
    from projector import Projector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALPHA = 0.5
df = pd.read_pickle(PROJECT_ROOT / "data" / "processed" / "recipes_10k.pkl")
final = np.load(PROJECT_ROOT / "data" / "processed" / "embeddings_final.npy")

base = SentenceTransformer("all-MiniLM-L6-v2")
proj = Projector()
proj.load_state_dict(
    torch.load(PROJECT_ROOT / "results" / "taste_projector.pt", map_location="cpu")
)
proj.eval()

def embed(name, ingredients):
    text = f"{name}. Ingredients: {', '.join(ingredients)}."
    v = base.encode(text, normalize_embeddings=True)
    with torch.no_grad():
        z = proj(torch.tensor(v, dtype=torch.float32).unsqueeze(0)).numpy()[0]
    return np.hstack([np.sqrt(ALPHA) * v, np.sqrt(1 - ALPHA) * z])

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print('Usage: python src/recommend.py "Recipe name" "ingredient 1, ingredient 2, ..."')
        sys.exit(1)
    name = sys.argv[1]
    ingredients = [x.strip() for x in sys.argv[2].split(",")]
    q = embed(name, ingredients)
    scores = final @ q
    for i in np.argsort(-scores)[:5]:
        print(f"{scores[i]:.3f}  {df['name'].iloc[i]}")