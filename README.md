# 🍔 Taste Embedding Learning for Recipes

Learning vector representations ("taste embeddings") of recipes so similar dishes sit close together and different dishes sit far apart. Here, **"taste" means dish type** (what kind of dish it is based on its name and ingredients), not literal flavor chemistry.

The project starts from a pretrained sentence-embedding model (`all-MiniLM-L6-v2`), strips the 8 main category words from recipe names to prevent label leakage, trains a small projection head on top of the frozen vectors, chooses the blend weight `α` strictly on a validation split, and reports final metrics once on an untouched test split.

---

## 🏆 Key Results

Evaluated on a **70 / 15 / 15 train / validation / test split** (7,000 / 1,500 / 1,500 recipes, seed `42`), with the 8 main category words stripped from recipe names before embedding. `α` was selected on **validation** `category_match@10` (`val_jaccard@10` breaks ties), picking **`α = 0.25`**. The table below is the single final **test** run (`results/final_results.csv`, 47 train-fitted label terms appearing ≥ 50 times in train):

| Model | Category match@10 | Label overlap (Jaccard)@10 |
|---|---|---|
| Raw pretrained embedding | 0.517 | 0.337 |
| Learned embedding | 0.602 | 0.407 |
| **Blend (raw weight α = 0.25)** | **0.608** | **0.412** |
| Random (chance) | 0.181 | n/a |

- The blended model improves neighbor category match by **+9.1 percentage points** over the raw baseline (3.36× random chance).
- Removing category words (`salad`, `soup`, `casserole`, etc.) from embedded recipe names lowers the headline score compared to unstripped names, because the model can no longer read the label straight out of the title.

### Before vs. After Stripping Category Words (same 70/15/15 split)

| Setup | Chosen α (by val) | Raw test match@10 / Jaccard@10 | Learned test match@10 / Jaccard@10 | Blend test match@10 / Jaccard@10 |
|---|---|---|---|---|
| Before stripping | 0.25 | 0.602 / 0.361 | 0.684 / 0.430 | 0.696 / 0.435 |
| **After stripping (current)** | **0.25** | **0.517 / 0.337** | **0.602 / 0.407** | **0.608 / 0.412** |

---

## 🍔 Burger vs. Dosa (Qualitative Check)

Cosine similarity of a dataset burger recipe against hand-written (`chicken burger`, `dosa`) and dataset (`pizza`, `chocolate cake`) dishes (`results/burger_dosa_comparison.csv`, `results/blend_sweep.csv`). This check is **reported for illustration only** and is **not** used to choose `α`.

| Pair | Raw | Learned | Blend (α = 0.25) |
|---|---|---|---|
| burger vs chicken burger | 0.663 | 0.730 | 0.714 |
| burger vs pizza | 0.560 | 0.669 | 0.642 |
| burger vs dosa | 0.363 | 0.647 | 0.576 |
| burger vs cake | 0.273 | 0.460 | 0.413 |

All tested `α` values (including raw alone and learned alone) keep the intuitive order (`chicken burger > pizza > dosa > cake`):

| α (raw weight) | Val category match@10 | Val Jaccard@10 | `order_ok` |
|---|---|---|---|
| 0.00 (learned only) | 0.583 | 0.395 | ✅ yes |
| **0.25 (selected)** | **0.590** | **0.400** | ✅ **yes** |
| 0.50 | 0.584 | 0.394 | ✅ yes |
| 0.75 | 0.564 | 0.378 | ✅ yes |
| 1.00 (raw only) | 0.501 | 0.332 | ✅ yes |

(`order_ok` checks `chicken burger > dosa`, `pizza > dosa`, and `dosa > cake`.)

---

## 📸 Screenshot

> _Screenshot placeholder: add a capture of the running web chat UI here (e.g., `docs/screenshot.png`)._

---

## 📊 Detailed Evaluation

### Effect of adding tags to the text (no training)
Leave-one-out neighbors over all 10,000 recipes with category words stripped (`results/knn_evaluation.csv`; Jaccard is computed over all `search_terms`):

| Text | Category match@10 | Jaccard@10 (all `search_terms`) |
|---|---|---|
| A: cleaned name + ingredients | 0.516 | 0.336 |
| B: A + filtered tags | 0.536 | 0.358 |

Version **A** is used for all subsequent experiments so `search_terms`/tags stay out of the embedded text.

### Per-category match@10 (test split)
From `results/per_category_results.csv`:

| Category | Raw | Learned | Blend (α = 0.25) |
|---|---|---|---|
| 🥞 breakfast | 0.452 | 0.542 | 0.546 |
| 🥘 casserole | 0.200 | 0.123 | 0.177 |
| 🍰 dessert | 0.785 | 0.898 | 0.893 |
| 🍽️ dinner | 0.599 | 0.707 | 0.721 |
| 🥪 lunch | 0.200 | 0.333 | 0.311 |
| ❓ other | 0.358 | 0.309 | 0.341 |
| 🥗 salad | 0.321 | 0.496 | 0.488 |
| 🍟 side | 0.348 | 0.490 | 0.473 |
| 🥣 soup | 0.330 | 0.429 | 0.421 |

![Per-category comparison](results/per_category_comparison.png)

Once category words are stripped from titles, `salad`, `soup`, and `casserole` score much lower because their titles no longer reveal the label, while `dessert` (`0.893`) and `dinner` (`0.721`) remain strong. `casserole` has the lowest match@10 (`0.177`) because it is rare (203 recipes) and its ingredients closely resemble general dinner dishes without the word "casserole".

### Embedding map

![Final embedding map](results/final_embedding_map.png)

2D UMAP projection of the final blended embeddings (`α = 0.25`). Desserts form a distinct cluster on the right, breakfast bridges desserts and savory dishes, and soups, salads, casseroles, sides, lunches, and dinners largely overlap. Because the map includes training recipes, the held-out test table above is the primary evaluation.

---

## 💻 CLI Demo

```bash
python src/recommend.py "Dosa" "rice, urad dal, fenugreek seeds, salt, oil"
```

```text
0.816  WW Rajasthani Dal Potli
0.800  Easy Curried Yellow Dal (Yellow Split Peas)
0.798  Chana Dal With Bell Pepper
0.797  Cousin Helen's Dal
0.794  Chow-Chow (Chayote) Sabzi
```

The 10,000-recipe sample contains 0 dosa recipes, and all 5 nearest neighbors are South Asian lentil/vegetable dishes (cosine similarity scores).

---

## 🌐 Web App & Search

A lightweight FastAPI backend (`server/`) + vanilla HTML/CSS/JS frontend (`client/`).

### How search works
- **Larger search index (`src/build_search_index.py`):** Builds a separate, memory-mapped `float16` vector file (`search_embeddings.npy`) and SQLite metadata DB (`search_index.db`) from `data/raw/recipes.csv` without altering the 10k train/val/test split or reported metrics. Set `INDEX_DIR` to point the server at it (e.g., on another drive); if unset, `server/retrieval.py` falls back to `data/processed/`. On this machine, a **100,000-recipe random sample** (`seed=42`, ~97.7 MB vectors + ~31.1 MB SQLite) is used instead of all 494,963 recipes due to RAM (7.91 GB) and CPU encoding speed (~116 rec/s; full build ~75 min).
- **Generic dish lookup (no LLM required):** `server/chat.py` strips generic request phrases (e.g., *"recipes similar to"*, *"something like a"*) and dietary words (`vegetarian`, `vegan`, `gluten-free`) to extract the dish name. `server/retrieval.py` finds the best whole-word match in recipe titles (preferring exact match, then shortest title, then alphabetical order; checking dietary-filtered matches first when a filter is requested). It embeds that matched recipe's name + ingredients, lists the matched recipe first (`1.000`), and returns the closest neighbors.
- **Explicit ingredients & unknown dishes:** Messages in `"Dish: ing1, ing2"` format skip lookup and embed directly. If no recipe matches and no ingredients are provided, the app asks for ingredients (or a dish name) instead of returning unrelated matches.
- **Endpoints & UI:** `GET /health`, `POST /similar` (`k` in `1–10`), `POST /chat` (`user` max 500 chars, `assistant` max 4,000 chars). Works with `LLM_PROVIDER=none` by default, or optional `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY`. The UI displays raw cosine similarity (`Similarity: 0.74`), expandable ingredients, up to 4 tag chips, and a **Find Similar Recipe** form.

### Search limitations
- Because the 100k index is a random sample (not the full 494,963 recipes), rare dishes may still be missing and prompt you for ingredients.
- Short dish names such as `"dosa"` can give weak results because different variants get averaged together (e.g., sweet/cake variants alongside savory ones).
- Free-text attribute requests like `"light"` or `"no baking"` aren't understood without an LLM; use a dish name or `"Dish: ingredient 1, ingredient 2"` format instead.
- Name lookup is a single generic word-boundary match ranked by exactness and title length (no typo correction, synonyms, or popularity ranking), and duplicate recipe names exist in Food.com.
- Embeddings in the larger index are stored as `float16` for memory efficiency, introducing negligible rounding differences vs. `float32`.
- Dietary filters (`vegetarian`, `vegan`, `gluten-free`) rely solely on dataset `search_terms` tags and are **not allergy-safe**.
- Run `python -m unittest tests/test_search_chat.py -v` (with `INDEX_DIR` set if using the larger index) to verify `dosa`, `recipes similar to dosa`, `burger`, `vegetarian burger`, and unknown-dish handling.

---

## 📊 Dataset & Method

- **Dataset:** [Food.com Recipes with Search Terms and Tags](https://www.kaggle.com/datasets/shuyangli94/foodcom-recipes-with-search-terms-and-tags) (Kaggle; 494,963 recipes). A random sample of **10,000 recipes** (seed `42`) is used. `data/raw/` and `data/processed/` are git-ignored.
- **Preprocessing (`src/prepare_data.py`, `src/utils.py`):** Strips the 8 main category words (and plurals: `dessert`, `breakfast`, `salad`, `soup`, `casserole`, `side`, `lunch`, `dinner`) from embedded recipe names and queries while keeping original names for display. `text_B` removes 9 generic tags (`time-to-make`, `course`, `main-ingredient`, `preparation`, `occasion`, `dietary`, `equipment`, `cuisine`, `taste-mood`) and keeps up to 15 tags; `text_A` (name + ingredients only) is used for training and retrieval.
- **Model (`src/projector.py`, `src/train_taste_model.py`):** Frozen `all-MiniLM-L6-v2` (384-d) → `Linear(384, 512) → ReLU → Dropout(0.1) → Linear(512, 128) → L2 normalize`. Trained with soft contrastive loss over batch label Jaccard overlap (temperature `0.1`, Adam `lr=1e-3`, `weight_decay=1e-5`, batch size `256`, `30` epochs) using the **47** `search_terms` appearing ≥ 50 times in the 7,000-recipe **train** split.
- **Blending (`src/blend_eval.py`, `src/final_report.py`):** Concatenates `[sqrt(α)·raw, sqrt(1−α)·learned]` (512-d unit vector). The `val`-selected `α` is saved to `results/model_config.json` and reused by `final_report.py`, `recommend.py`, and `server/retrieval.py`.

---

## 🛠️ Setup & How to Run (macOS / Linux & Windows)

### 1. Create a virtual environment and install dependencies

- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```
- **Windows (PowerShell):**
  ```powershell
  py -3.13 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```
  > Requires **`pandas>=3.0`** to read `data/processed/recipes_10k.pkl`. On Windows without an NVIDIA GPU (or if newer PyTorch fails with missing `VCRUNTIME140_THREADS.dll`), install `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`.

### 2. Build processed data (needed on a fresh clone)

Download `recipes.csv` from the Kaggle link above, place it at `data/raw/recipes.csv`, and run:

```bash
python src/setup_data.py
```

This runs the full pipeline in order (`prepare_data` → `embed_recipes` → `evaluate` → `train_taste_model` → `compare_learned` → `blend_eval` → `final_report` → `visualize`).

### 3. Build a larger search index (optional, recommended)

To search more than the 10k evaluation set without changing any train/val/test metrics:

```bash
python src/build_search_index.py --out-dir /path/to/index --sample 100000
```

Use `--sample 0` for the full 494,963-recipe dataset on faster hardware. Point the server at it with `INDEX_DIR`:

- **macOS / Linux:** `INDEX_DIR=/path/to/index uvicorn server.app:app --reload --port 8000`
- **Windows (PowerShell):** `$env:INDEX_DIR="D:\TasteEmbeddingIndex"; uvicorn server.app:app --reload --port 8000`

### 4. Build the full-dataset lookup database (optional, recommended)

To match dish names against all **494,963** recipes without computing embeddings for every row, build a text-only SQLite database (~153 MB, ~1 min):

```bash
python src/build_full_lookup.py --out-db /path/to/full_lookup.db
```

Without `--out-db`, it writes to `data/processed/search_index/full_lookup.db`. Point the server at it using `LOOKUP_DB` (optionally alongside `INDEX_DIR`):

- **macOS / Linux:**
  ```bash
  INDEX_DIR=/path/to/index LOOKUP_DB=/path/to/full_lookup.db uvicorn server.app:app --reload --port 8000
  ```
- **Windows (PowerShell):**
  ```powershell
  $env:INDEX_DIR="D:\TasteEmbeddingIndex"
  $env:LOOKUP_DB="D:\TasteEmbeddingIndex\full_lookup.db"
  uvicorn server.app:app --reload --port 8000
  ```

**If it isn't built:** `server/retrieval.py` checks `LOOKUP_DB`, then `<INDEX_DIR>/full_lookup.db`, then `data/processed/search_index/full_lookup.db`. If none exist, the app still runs and falls back to looking up dish names in `search_index.db` (if `INDEX_DIR` is set) or the 10k `data/processed/recipes_10k.pkl` dataset — rare dishes are less likely to match and will prompt for ingredients instead.

### 5. Configure `.env` (optional) and start the web app

Copy `.env.example` to `.env` (`cp` on macOS/Linux, `Copy-Item` on Windows) only if you want Anthropic Claude chat. Then run:

```bash
uvicorn server.app:app --reload --port 8000
```

Open **http://localhost:8000**. All scripts use `pathlib.Path` relative to the project root and `map_location="cpu"` for PyTorch weights.

---

## ⚠️ Limitations

- Results come from a single run (seed `42`) on a 10,000-recipe sample.
- Labels describe course, diet, and metadata rather than flavor compounds — "taste" here means **dish type**.
- Dietary filters (`vegetarian`, `vegan`, `gluten-free`) rely solely on dataset `search_terms` tags and are **not allergy-safe** or medically verified.
- Only the 8 main category words (and simple plurals) are stripped from recipe names before embedding; other label words may remain in recipe names.
- The burger/dosa check uses four hand-picked pairs as a qualitative sanity check, not a formal benchmark.
- Hand-written queries (`dosa`, `chicken burger`) are out of distribution; the 10k sample contains no dosa recipes.
- The `other` category is a catch-all, and `casserole` has only 203 recipes across the 10k sample.

---

## 📁 Project Structure

```text
Taste-Embedding-Learning/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── .env.example
├── presentation.pptx
├── Taste Embedding Learning - Report.pdf
├── client/          # index.html, app.js, styles.css
├── server/          # app.py, chat.py, retrieval.py
├── data/            # raw/recipes.csv and processed/ (git-ignored)
├── notebooks/       # data_exploration.ipynb
├── src/             # utils.py, setup_data.py, build_search_index.py, build_full_lookup.py, projector.py, pipeline scripts, recommend.py
├── tests/           # test_search_chat.py
└── results/         # model_config.json, CSVs, PNG figures, taste_projector.pt
```

---

## ✅ Acknowledgments

- Recipe data: Food.com via the [Kaggle dataset](https://www.kaggle.com/datasets/shuyangli94/foodcom-recipes-with-search-terms-and-tags).
- Embeddings: [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (`sentence-transformers`).

## 📄 License

The code in this repository is released under the MIT License (see `LICENSE`).
The recipe data is not included and remains subject to its own terms on Kaggle.

## 👥 Authors

**Thrivikram Pudi** - [GitHub](https://github.com/SiddhuPudi)
**Abdul Sami** - [GitHub](https://github.com/abdulsami-S)
