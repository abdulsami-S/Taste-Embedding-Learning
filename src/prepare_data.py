import ast

import pandas as pd

try:
    from src.utils import DATA_RAW_PATH, PROCESSED_DIR, RANDOM_SEED, ensure_dirs, format_recipe_text, strip_label_words
except ImportError:
    from utils import DATA_RAW_PATH, PROCESSED_DIR, RANDOM_SEED, ensure_dirs, format_recipe_text, strip_label_words

ensure_dirs()
df = pd.read_csv(DATA_RAW_PATH)

# 1. Sample for speed
df = df.sample(n=10000, random_state=RANDOM_SEED).reset_index(drop=True)

# 2. Convert list/set-looking strings into real Python objects
def parse(x):
    try:
        return ast.literal_eval(x)
    except Exception:
        return []

df["ingredients"] = df["ingredients"].apply(parse)
df["tags"] = df["tags"].apply(parse)
df["search_terms"] = df["search_terms"].apply(parse)

# 3. Remove generic tags that carry no taste information
noise_tags = {
    "time-to-make", "course", "main-ingredient", "preparation",
    "occasion", "dietary", "equipment", "cuisine", "taste-mood",
}
df["tags"] = df["tags"].apply(lambda t: [x for x in t if x not in noise_tags])

# 4. Fill missing descriptions
df["description"] = df["description"].fillna("")

# 5. Strip the 8 main category words (and plurals) from names before embedding
#    Original `name` is preserved unchanged for UI/CLI display.
stripped_names = df["name"].apply(strip_label_words)
changed = (stripped_names != df["name"].astype(str).str.strip()).sum()
print(f"Stripped category words from {changed} / {len(df)} recipe names for embedding text.")

# Version A: cleaned name + ingredients only
df["text_A"] = df.apply(
    lambda r: format_recipe_text(r["name"], r["ingredients"], strip_labels=True), axis=1
)

# Version B: adds filtered tags
df["text_B"] = df.apply(
    lambda r: format_recipe_text(r["name"], r["ingredients"], tags=r["tags"], strip_labels=True), axis=1
)

# 6. Save for the next step
out_path = PROCESSED_DIR / "recipes_10k.pkl"
df[["id", "name", "ingredients", "tags", "search_terms", "text_A", "text_B"]].to_pickle(out_path)

print(df.shape)
print(df["text_A"].iloc[0])
print(df["text_B"].iloc[0])
