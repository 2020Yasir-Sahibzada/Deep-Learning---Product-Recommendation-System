"""Quickly load every model saved under individual_model_outputs."""
from pathlib import Path

from inference import Recommender


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "individual_model_outputs"


def main() -> None:
    checkpoints = sorted(MODEL_DIR.rglob("*.pt"))

    for checkpoint in checkpoints:
        recommender = Recommender(
            model_name=checkpoint.parent.name,
            source="notebook",
            model_path=checkpoint,
            preprocessing_path=checkpoint.parent / "preprocessing.joblib",
        )
        selected_product_id = recommender.catalog.iloc[0]["product_id"]
        results = recommender.recommend_topk(selected_product_id, k=3)
        print(f"OK {checkpoint.parent.name}: {len(results)} recommendations")

    print(f"Checked {len(checkpoints)} model files.")


if __name__ == "__main__":
    main()

