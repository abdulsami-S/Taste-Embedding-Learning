# 🍔 Taste Embedding Learning for Recipes

Learning vector representations ("taste embeddings") of recipes so similar dishes sit close together and different dishes sit far apart. For example, a burger and a chicken burger should be close, while a burger and a dosa should be farther apart.

The project starts from a pretrained sentence-embedding model (`all-MiniLM-L6-v2`), evaluates how well it groups recipes, trains a lightweight projection head to improve retrieval, and blends the raw and learned embeddings to preserve intuitive dish-level similarity. It also ships with a cross-platform (macOS / Linux / Windows) **FastAPI + vanilla JS web app** and a **CLI recommender**.

---

## 🏆 Key Results

Evaluated on **2,000 held-out recipes**, retrieving the 10 nearest neighbors from the **8,000 training recipes** (seed `42`).

| Model | Category match@10 | Label overlap (Jaccard)@10 |
|---|---|---|
| Raw pretrained embedding | 0.599 | 0.359 |
| Learned embedding | 0.676 | **0.419** |
| **Blend (raw weight α = 0.5)** | **0.679** | 0.416 |
| Random (chance) | 0.181 | n/a |

- Both the learned and blended embeddings improve neighbor category match by **~8 percentage points** over the pretrained baseline.
- The blend and the learned model are effectively tied on retrieval metrics, and the **α = 0.5 blend** is selected because it restores intuitive dish-level ordering (see [Burger vs dosa](#-burger-vs-dosa-a-trade-off-and-its-fix)).

---

## 🚀 Quick Start (Web App)

If you already have `data/processed/` (`recipes_10k.pkl`, `embeddings_final.npy`) and `results/taste_projector.pt`, you do **not** need to download the raw 800 MB CSV or retrain anything.

### 1. Create and activate a virtual environment

- **macOS / Linux**:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```
- **Windows (PowerShell)**:
  ```powershell
  py -3.13 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```

### 2. Install dependencies

All ML and web backend dependencies live in the single root `requirements.txt` (requires **`pandas>=3.0`** to load `data/processed/recipes_10k.pkl`):

```bash
pip install -r requirements.txt
```

> **Windows tip:** If you don't have an NVIDIA GPU, or if newer PyTorch wheels fail to import due to a missing `VCRUNTIME140_THREADS.dll`, install the CPU wheel first:
> ```powershell
> pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

### 3. Configure environment variables (optional)

The app works **out of the box with no API key** (`LLM_PROVIDER=none`), returning formatted embedding search results. To enable Claude-powered intent classification and natural-language summaries:

- **macOS / Linux**: `cp .env.example .env`
- **Windows (PowerShell)**: `Copy-Item .env.example .env`

Then edit `.env`:

```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your_key_here
LLM_MODEL=claude-haiku-4-5-20251001
```

### 4. Start the web server

```bash
uvicorn server.app:app --reload --port 8000
```

Open **http://localhost:8000** in your browser. All paths in `server/` and `src/` are resolved relative to the project root using `pathlib.Path`, so commands work on macOS, Linux, and Windows regardless of working directory.

> **First run note:** `sentence-transformers` downloads `all-MiniLM-L6-v2` (~90 MB) from Hugging Face and caches it locally (override the cache folder with `HF_HOME` if needed).

---

## 💻 CLI Recommendation

Query the blended embeddings directly from the command line:

```bash
python src/recommend.py "Dosa" "rice, urad dal, fenugreek seeds, salt, oil"
```

```text
0.739  Binch Akara (Bean Drops)
0.723  WW Rajasthani Dal Potli
0.719  Pumpkin Hummus
0.718  Pita Panini
0.715  Hummus Bi Tahina (Turkish Hummus)
```

Although the 10,000-recipe sample contains **0 dosa recipes**, several of the nearest neighbors are legume-based dishes (beans, dal, chickpeas).

---

## 🌐 Web Application & API

- **Backend (`server/`)**: FastAPI server that loads `recipes_10k.pkl`, `embeddings_final.npy`, `all-MiniLM-L6-v2`, and `results/taste_projector.pt` (with `map_location="cpu"`) on startup via a lifespan hook.
- **Frontend (`client/`)**: Vanilla HTML/CSS/JS interface with:
  - Chat view with pre-wrapped text responses, auto-scrolling, loading spinner, example prompt buttons, and a **New Chat** reset button
  - Recipe cards showing % cosine match, expandable ingredient lists (collapsed past 8 ingredients), and up to 4 tag chips
  - Dedicated **Find Similar Recipe** form backed by `POST /similar`

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok", "recipes": 10000}` |
| `POST` | `/similar` | Finds the `k` nearest recipes (`k` clamped to `1–10`) for a dish name and ingredient list |
| `POST` | `/chat` | Accepts the last 10 chat messages (`content` max 500 chars) and returns `{reply, query, results}` |

Example `/similar` request:

```json
{
  "name": "Dosa",
  "ingredients": ["rice", "urad dal", "fenugreek seeds", "salt", "oil"],
  "k": 5
}
```

#### Chat modes (`server/chat.py`)
- **`LLM_PROVIDER=none` (default):** Always runs similarity search against the user's latest message and returns a bulleted list of matches with scores.
- **`LLM_PROVIDER=anthropic`:** Uses Claude to classify intent (`"recommend"` vs `"other"`) and extract dish name/ingredients if provided. For `"recommend"`, it writes a 3–5 sentence summary grounded strictly in the retrieved recipes. For `"other"`, it returns a fixed redirect prompt asking for ingredients or a dish.

---

## 📊 Dataset

[Food.com Recipes with Search Terms and Tags](https://www.kaggle.com/datasets/shuyangli94/foodcom-recipes-with-search-terms-and-tags) (Kaggle).

- 494,963 recipes with 10 columns: `id`, `name`, `description`, `ingredients`, `ingredients_raw_str`, `serving_size`, `servings`, `steps`, `tags`, `search_terms`.
- A random sample of **10,000 recipes** (seed `42`) is used across all experiments (`data/processed/recipes_10k.pkl`).
- `search_terms` (e.g., `dessert`, `dinner`, `vegetarian`, `low-carb`) are used strictly as labels and are never included in the embedded text.
- The raw CSV and processed files are git-ignored; download the dataset and place it at `data/raw/recipes.csv` to reproduce the full pipeline.

---

## 🧪 Method

### 1. Recipe text (`src/prepare_data.py`)
Each recipe is formatted into one string:

```text
Chicken burger. Ingredients: chicken patty, burger bun, lettuce, tomato, mayonnaise, onion.
```

Two text variants were tested:
- **A**: `name` + `ingredients`
- **B**: `A` + filtered `tags` (up to 15 tags after removing 9 generic tags: `time-to-make`, `course`, `main-ingredient`, `preparation`, `occasion`, `dietary`, `equipment`, `cuisine`, `taste-mood`)

Version **A** is used for all experiments after the initial comparison.

### 2. Baseline embedding (`src/embed_recipes.py`)
`all-MiniLM-L6-v2` from `sentence-transformers` produces 384-dimensional L2-normalized vectors. Similarity is cosine similarity (dot product).

### 3. Learned taste embedding (`src/projector.py`, `src/train_taste_model.py`)
A small MLP projection head trained on top of the frozen baseline vectors:

- **Architecture**: `Linear(384, 512) → ReLU → Dropout(0.1) → Linear(512, 128) → L2 normalize`
- **Labels**: the **51** `search_terms` appearing at least 50 times, encoded as multi-hot vectors
- **Loss**: soft contrastive loss — target similarity between pairs in a batch is the Jaccard overlap of their label sets, matched via softmax over cosine similarities (temperature `0.1`)
- **Training**: Adam (`lr=1e-3`, `weight_decay=1e-5`), batch size `256`, `30` epochs, 80/20 train/test split (seed `42`)

### 4. Blend (`src/blend_eval.py`, `src/final_report.py`)
Raw (384-d) and learned (128-d) vectors are concatenated as `[sqrt(α) · raw, sqrt(1 − α) · learned]`, producing a 512-d vector whose dot product equals `α · raw_similarity + (1 − α) · learned_similarity`. The final model uses **α = 0.5**.

### 5. Evaluation
For each held-out recipe, the 10 nearest training recipes are retrieved and scored on:

- **Category match@10**: fraction of neighbors sharing the recipe's main category, assigned by first match in priority order: `dessert`, `breakfast`, `salad`, `soup`, `casserole`, `side`, `lunch`, `dinner` (else `other`)
- **Jaccard@10**: mean Jaccard overlap of label sets between a recipe and its neighbors (full `search_terms` in `evaluate.py`; the 51 filtered labels in `train_taste_model.py`, `blend_eval.py`, and `final_report.py`)
- **Chance**: probability two random recipes share a main category (`0.181` on the training distribution; `0.180` across all 10,000 recipes)

---

## 📈 Experimental Results

### Effect of adding tags to the text (no training)
Leave-one-out neighbors over all 10,000 recipes (`results/knn_evaluation.csv`):

| Text | Category match@10 | Jaccard@10 |
|---|---|---|
| A: name + ingredients | 0.605 | 0.360 |
| B: A + filtered tags | 0.610 | 0.377 |

Tags add very little, so recipe names and ingredients carry most of the signal.

### Per-category match@10 (held-out)
From `results/per_category_results.csv`:

| Category | Raw | Learned | Blend (0.5) |
|---|---|---|---|
| 🥞 breakfast | 0.467 | 0.569 | 0.565 |
| 🥘 casserole | 0.622 | 0.728 | 0.755 |
| 🍰 dessert | 0.803 | 0.899 | 0.887 |
| 🍽️ dinner | 0.641 | 0.724 | 0.741 |
| 🥪 lunch | 0.191 | 0.307 | 0.266 |
| ❓ other | 0.371 | 0.336 | 0.383 |
| 🥗 salad | 0.779 | 0.924 | 0.907 |
| 🍟 side | 0.404 | 0.527 | 0.491 |
| 🥣 soup | 0.852 | 0.930 | 0.924 |

![Per-category comparison](results/per_category_comparison.png)

The learned embedding beats the baseline in every category except the catch-all `other` (`0.336` vs `0.371`); the blend recovers it (`0.383`). `lunch` stays weak because it describes *when* a dish is eaten rather than *what* is in it.

### Embedding map

![Final embedding map](results/final_embedding_map.png)

2D UMAP projection of the final blended embeddings (`results/final_embedding_map.png`). Soup and salad form tight clusters, desserts form a large region, and breakfast sits between dessert and dinner. Dinner, lunch, side, and casserole overlap. Because this plot includes training recipes, the held-out metrics above are the primary evaluation.

### 🍔 Burger vs dosa: a trade-off and its fix

Cosine similarity of a dataset burger recipe to hand-written (`chicken burger`, `dosa`) and dataset (`pizza`, `chocolate cake`) recipes (`results/burger_dosa_comparison.csv`, `results/blend_sweep.csv`):

| Pair | Raw | Learned | Blend (0.5) |
|---|---|---|---|
| burger vs chicken burger | 0.663 | 0.746 | 0.705 |
| burger vs pizza | 0.560 | 0.694 | 0.627 |
| burger vs dosa | 0.363 | **0.776** | 0.569 |
| burger vs cake | 0.273 | 0.496 | 0.384 |

Training purely on course/diet labels caused the learned model to rank dosa above chicken burger (grouping short vegetarian snack-like recipes together). Blending with the raw embedding restores the intuitive ordering.

Blend sweep (`results/blend_sweep.csv`; `order_ok` checks `chicken burger > dosa`, `pizza > dosa`, and `dosa > cake`):

| α (raw weight) | Category match@10 | Jaccard@10 | `order_ok` |
|---|---|---|---|
| 0.00 (learned only) | 0.676 | 0.419 | ❌ no |
| 0.25 | 0.683 | 0.425 | ❌ no |
| **0.50** | **0.679** | **0.416** | ✅ **yes** |
| 0.75 | 0.659 | 0.400 | ✅ yes |
| 1.00 (raw only) | 0.599 | 0.359 | ✅ yes |

---

## 🛠️ Full Pipeline (From Raw Dataset)

With `data/raw/recipes.csv` in place and your virtual environment activated, run these scripts in order:

```bash
python src/prepare_data.py        # clean data, sample 10k recipes, build text A and B
python src/embed_recipes.py       # compute baseline embeddings for text A and B
python src/compare_recipes.py     # burger / pizza / cake / dosa similarity (raw)
python src/visualize.py           # UMAP plot of raw embeddings (A vs B)
python src/evaluate.py            # leave-one-out kNN eval of raw embeddings
python src/train_taste_model.py   # train the projection head & save weights
python src/compare_learned.py     # raw vs learned on the demo pairs
python src/blend_eval.py          # sweep raw/learned blend weight α
python src/final_report.py        # save embeddings_final.npy, tables & figures
```

Tested on **Python 3.13 / 3.14** across **macOS and Windows** with fixed random seed `42`.

---

## ⚠️ Limitations

- Results come from a single run (seed `42`) on a 10,000-recipe sample; small differences (e.g., `0.679` vs `0.676`) are within noise.
- Labels describe course, diet, and metadata rather than flavor chemistry, so "taste" here reflects *dish type* rather than literal flavor profile.
- The blend weight α was selected on the same held-out split used to report final metrics, making the reported blend score slightly optimistic.
- Hand-written test recipes (`dosa`, `chicken burger`) are out of distribution; the 10k sample contains no dosa recipes.
- The burger/dosa ordering check uses four hand-picked pairs as a qualitative sanity check, not a formal benchmark.
- The `other` category is a catch-all and not meaningful to interpret on its own.

---

## 📁 Project Structure

```text
Taste-Embedding-Learning/
├── README.md
├── LICENSE
├── requirements.txt                           # Single merged ML + server deps
├── .gitignore
├── .env.example
├── presentation.pptx
├── Taste Embedding Learning - Report.pdf
├── client/
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── server/
│   ├── app.py                                 # FastAPI app & static file mount
│   ├── chat.py                                # Intent & reply (none / anthropic)
│   └── retrieval.py                           # Embedding & top-k search
├── data/
│   ├── raw/recipes.csv                        # Git-ignored (Kaggle download)
│   └── processed/                             # Git-ignored generated files
├── notebooks/
│   └── data_exploration.ipynb
├── src/
│   ├── prepare_data.py
│   ├── embed_recipes.py
│   ├── compare_recipes.py
│   ├── visualize.py
│   ├── evaluate.py
│   ├── projector.py
│   ├── train_taste_model.py
│   ├── compare_learned.py
│   ├── blend_eval.py
│   ├── final_report.py
│   └── recommend.py
└── results/
    ├── embedding_map.png
    ├── final_embedding_map.png
    ├── per_category_comparison.png
    ├── final_results.csv
    ├── per_category_results.csv
    ├── blend_sweep.csv
    ├── burger_dosa_comparison.csv
    ├── knn_evaluation.csv
    └── taste_projector.pt
```

---

## ✅ Acknowledgments

- Recipe data: Food.com via the [Kaggle dataset](https://www.kaggle.com/datasets/shuyangli94/foodcom-recipes-with-search-terms-and-tags).
- Embeddings: [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (`sentence-transformers`).

## 📄 License

Code is released under the MIT License (see [LICENSE](LICENSE)). The recipe dataset is not included and remains subject to its own Kaggle terms.

## 👥 Authors

- **Thrivikram Pudi** — [GitHub](https://github.com/SiddhuPudi)
- **Abdul Sami** — [GitHub](https://github.com/abdulsami-S)
