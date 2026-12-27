"""Run a Top-K recommendation from any saved model artifact set."""
from __future__ import annotations

import argparse
from typing import Any

from inference import Recommender, available_models


def _parse_id(value: str | None) -> Any:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="context_aware_two_tower",
        help="context_aware_two_tower, matrix_factorization, "
        "neural_collaborative_filtering, or content_only_item_to_item",
    )
    parser.add_argument(
        "--source",
        choices=("notebook", "comparison", "output"),
        default="notebook",
        help="individual notebook exports, shared-pipeline comparison, or legacy Output folder",
    )
    parser.add_argument("--product-id", help="Selected product ID (defaults to first catalog item)")
    parser.add_argument("--user-id", help="User ID (unknown IDs use the unknown-user index)")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model-path", help="Optional explicit checkpoint path")
    parser.add_argument("--preprocessing-path", help="Optional explicit preprocessing path")
    parser.add_argument("--list-models", action="store_true", help="List model IDs for this source")
    args = parser.parse_args()

    if args.list_models:
        for model_id in available_models(args.source):
            print(model_id)
        return
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    recommender = Recommender(
        model_name=args.model,
        source=args.source,
        device=args.device,
        model_path=args.model_path,
        preprocessing_path=args.preprocessing_path,
    )
    product_id = (
        _parse_id(args.product_id)
        if args.product_id is not None
        else recommender.catalog.iloc[0]["product_id"]
    )
    user_id = _parse_id(args.user_id)

    results = recommender.recommend_topk(
        selected_product_id=product_id,
        user_id=user_id,
        k=args.top_k,
    )
    print(f"Model: {recommender.model_id} ({args.source})")
    print(f"Selected product: {product_id}; user: {user_id}")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

