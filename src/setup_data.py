"""Cross-platform setup script to build data/processed/ and results/ from data/raw/recipes.csv."""

import subprocess
import sys

try:
    from src.utils import DATA_RAW_PATH, PROJECT_ROOT, ensure_dirs
except ImportError:
    from utils import DATA_RAW_PATH, PROJECT_ROOT, ensure_dirs

STEPS = [
    "src/prepare_data.py",
    "src/embed_recipes.py",
    "src/evaluate.py",
    "src/train_taste_model.py",
    "src/compare_learned.py",
    "src/blend_eval.py",
    "src/final_report.py",
    "src/visualize.py",
]


def main() -> None:
    ensure_dirs()
    if not DATA_RAW_PATH.is_file():
        print(
            "Missing raw dataset:\n"
            f"  {DATA_RAW_PATH}\n\n"
            "Download 'Food.com Recipes with Search Terms and Tags' from Kaggle:\n"
            "  https://www.kaggle.com/datasets/shuyangli94/foodcom-recipes-with-search-terms-and-tags\n"
            "and place the CSV at data/raw/recipes.csv, then re-run:\n"
            "  python src/setup_data.py"
        )
        sys.exit(1)

    for step in STEPS:
        print(f"\n=== Running {step} ===", flush=True)
        result = subprocess.run([sys.executable, str(PROJECT_ROOT / step)], cwd=str(PROJECT_ROOT))
        if result.returncode != 0:
            print(f"\nFailed at {step} (exit code {result.returncode}).")
            sys.exit(result.returncode)

    print("\nSetup complete! Start the web app with:")
    print("  uvicorn server.app:app --reload --port 8000")


if __name__ == "__main__":
    main()
