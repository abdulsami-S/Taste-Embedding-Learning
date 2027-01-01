import sys

import numpy as np
import pandas as pd

try:
    from src.utils import (
        PROCESSED_DIR,
        embed_blended,
        format_recipe_text,
        load_alpha,
        load_base_model,
        load_projector,
    )
except ImportError:
    from utils import (
        PROCESSED_DIR,
        embed_blended,
        format_recipe_text,
        load_alpha,
        load_base_model,
        load_projector,
    )


def main() -> None:
    if len(sys.argv) < 3:
        print('Usage: python src/recommend.py "Recipe name" "ingredient 1, ingredient 2, ..."')
        sys.exit(1)

    recipes_path = PROCESSED_DIR / "recipes_10k.pkl"
    embeddings_path = PROCESSED_DIR / "embeddings_final.npy"
    if not recipes_path.is_file() or not embeddings_path.is_file():
        print("Processed data not found. Run: python src/setup_data.py")
        sys.exit(1)

    alpha = load_alpha(default=0.5)
    df = pd.read_pickle(recipes_path)
    final = np.load(embeddings_path)
    base = load_base_model()
    proj = load_projector()

    name = sys.argv[1]
    ingredients = [x.strip() for x in sys.argv[2].split(",") if x.strip()]
    text = format_recipe_text(name, ingredients, strip_labels=True)
    q = embed_blended(base, proj, text, alpha)
    scores = final @ q
    for i in np.argsort(-scores)[:5]:
        print(f"{scores[i]:.3f}  {df['name'].iloc[i]}")


if __name__ == "__main__":
    main()
