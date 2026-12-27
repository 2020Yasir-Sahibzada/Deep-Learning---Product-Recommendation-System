"""Load any saved recommender and return product recommendations."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import InconsistentVersionWarning

from model import load_model_checkpoint, normalize_model_name


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
MODEL_IDS = (
    "context_aware_two_tower",
    "matrix_factorization",
    "neural_collaborative_filtering",
    "content_only_item_to_item",
)
NOTEBOOK_FOLDERS = {
    "context_aware_two_tower": "content_aware_two_tower",
    "matrix_factorization": "matrix_factorization",
    "neural_collaborative_filtering": "neural_collaborative_filtering",
    "content_only_item_to_item": "content_only_item_to_item",
}
COMPARISON_CHECKPOINTS = {
    "context_aware_two_tower": "context_aware_two_tower.pt",
    "matrix_factorization": "matrix_factorization.pt",
    "neural_collaborative_filtering": "neural_collaborative_filtering.pt",
    "content_only_item_to_item": "content_only_item_to_item.pt",
}
META = ["product_id", "product_title", "category", "brand", "price_usd"]


def available_models(source: str = "notebook") -> tuple[str, ...]:
    """Return model IDs available in an artifact set."""
    source = _normalize_source(source)
    if source in {"notebook", "comparison"}:
        return MODEL_IDS
    return ("context_aware_two_tower",)


def _normalize_source(source: str) -> str:
    source = str(source).strip().lower().replace("-", "_")
    aliases = {"individual": "notebook", "individual_model_outputs": "notebook",
               "model_comparison_output": "comparison", "legacy": "output"}
    source = aliases.get(source, source)
    if source not in {"notebook", "comparison", "output"}:
        raise ValueError("source must be 'notebook', 'comparison', or 'output'.")
    return source


def _resolve_artifacts(
    model_name: str,
    source: str,
    model_path: str | Path | None,
    preprocessing_path: str | Path | None,
) -> tuple[str, Path, Path]:
    model_id = normalize_model_name(model_name)
    source = _normalize_source(source)
    if model_id not in available_models(source):
        raise ValueError(
            f"{model_name!r} is not available from source={source!r}. "
            f"Available models: {', '.join(available_models(source))}."
        )

    if model_path is not None:
        checkpoint_path = Path(model_path).expanduser().resolve()
        if preprocessing_path is None:
            prep_path = checkpoint_path.parent / "preprocessing.joblib"
        else:
            prep_path = Path(preprocessing_path).expanduser().resolve()
    elif source == "notebook":
        folder = NOTEBOOK_FOLDERS[model_id]
        artifact_dir = BASE_DIR / "individual_model_outputs" / folder
        checkpoint_path = artifact_dir / "model.pt"
        prep_path = artifact_dir / "preprocessing.joblib"
    elif source == "comparison":
        artifact_dir = BASE_DIR / "model_comparison_output"
        checkpoint_path = artifact_dir / COMPARISON_CHECKPOINTS[model_id]
        prep_path = artifact_dir / "preprocessing.joblib"
    else:
        checkpoint_path = PROJECT_DIR / "Output" / "two_tower.pt"
        prep_path = PROJECT_DIR / "Output" / "preprocessing.joblib"

    if preprocessing_path is not None and model_path is None:
        prep_path = Path(preprocessing_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    if not prep_path.is_file():
        raise FileNotFoundError(f"Preprocessing artifact not found: {prep_path}")
    return model_id, checkpoint_path, prep_path


def _pick(preprocessing: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in preprocessing:
            return preprocessing[name]
    raise KeyError(f"Preprocessing file is missing all expected keys: {', '.join(names)}")


def _load_preprocessing(path: Path) -> dict[str, Any]:
    # These project artifacts were saved with scikit-learn 1.10.0. Keep the
    # version warning from joblib out of normal inference output; the saved
    # objects are still validated below and should be loaded with the pinned
    # requirements when possible.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
        loaded = joblib.load(path)
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected a preprocessing dictionary in {path}")
    result = {
        "user_vocab": _pick(loaded, "user_vocab"),
        "prod_vocab": _pick(loaded, "prod_vocab", "product_vocab"),
        "cat_vocab": _pick(loaded, "cat_vocab", "category_vocab"),
        "brand_vocab": _pick(loaded, "brand_vocab"),
        "tfidf": _pick(loaded, "tfidf"),
        "price_scaler": _pick(loaded, "price_scaler"),
        "catalog": _pick(loaded, "catalog"),
    }
    if not isinstance(result["catalog"], pd.DataFrame):
        result["catalog"] = pd.DataFrame(result["catalog"])
    missing = set(META).difference(result["catalog"].columns)
    if missing:
        raise ValueError(f"Saved catalog is missing required columns: {sorted(missing)}")
    if result["catalog"].empty:
        raise ValueError("Saved product catalog is empty.")
    return result


def _clean_title(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.replace(r"\bmodel\s*\d+\b", "", regex=True, case=False)
    )


def _encode_ids(series: pd.Series, vocab: dict[Any, int]) -> np.ndarray:
    return series.map(vocab).fillna(0).to_numpy(dtype=np.int64, copy=True)


class Recommender:
    """Loaded model and preprocessing artifacts with a Top-K API."""

    def __init__(
        self,
        model_name: str = "context_aware_two_tower",
        source: str = "notebook",
        device: str | torch.device | None = None,
        model_path: str | Path | None = None,
        preprocessing_path: str | Path | None = None,
    ) -> None:
        self.model_id, self.model_path, self.preprocessing_path = _resolve_artifacts(
            model_name, source, model_path, preprocessing_path
        )
        if device is None or str(device) == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")

        checkpoint = torch.load(
            self.model_path, map_location=self.device, weights_only=True
        )
        self.model, self.model_kind = load_model_checkpoint(checkpoint, self.model_path)
        self.model = self.model.to(self.device).eval()
        self.preprocessing = _load_preprocessing(self.preprocessing_path)

        self.user_vocab = self.preprocessing["user_vocab"]
        self.prod_vocab = self.preprocessing["prod_vocab"]
        self.cat_vocab = self.preprocessing["cat_vocab"]
        self.brand_vocab = self.preprocessing["brand_vocab"]
        self.tfidf = self.preprocessing["tfidf"]
        self.price_scaler = self.preprocessing["price_scaler"]
        self.catalog = self.preprocessing["catalog"].copy().reset_index(drop=True)
        self._catalog_features = self._item_features(self.catalog)

    def _item_features(self, frame: pd.DataFrame) -> tuple[torch.Tensor, ...]:
        product_ids = _encode_ids(frame["product_id"], self.prod_vocab)
        category_ids = _encode_ids(frame["category"], self.cat_vocab)
        brand_ids = _encode_ids(frame["brand"], self.brand_vocab)
        price_values = pd.to_numeric(frame["price_usd"], errors="raise").to_numpy().reshape(-1, 1)
        if np.any(price_values < 0):
            raise ValueError("price_usd values must be non-negative.")
        prices = self.price_scaler.transform(np.log1p(price_values))
        text_features = self.tfidf.transform(_clean_title(frame["product_title"])).toarray()
        dense_features = np.column_stack([prices, text_features]).astype(np.float32)
        return (
            torch.as_tensor(product_ids, dtype=torch.long, device=self.device),
            torch.as_tensor(category_ids, dtype=torch.long, device=self.device),
            torch.as_tensor(brand_ids, dtype=torch.long, device=self.device),
            torch.as_tensor(dense_features, dtype=torch.float32, device=self.device),
        )

    def _selected_row(self, selected_product_id: Any) -> pd.DataFrame:
        product_ids = self.catalog["product_id"]
        matches = product_ids.eq(selected_product_id)
        if not matches.any():
            matches = product_ids.map(str).eq(str(selected_product_id))
        selected = self.catalog.loc[matches]
        if selected.empty:
            raise ValueError(
                f"Selected product {selected_product_id!r} is not in the saved catalog."
            )
        return selected.iloc[:1]

    @torch.inference_mode()
    def recommend_topk(
        self,
        selected_product_id: Any,
        user_id: Any = None,
        k: int = 3,
    ) -> pd.DataFrame:
        if k < 1:
            raise ValueError("k must be at least 1.")
        selected = self._selected_row(selected_product_id)
        selected_id = selected.iloc[0]["product_id"]
        selected_features = self._item_features(selected)
        encoded_user = int(self.user_vocab.get(user_id, 0))
        users = torch.tensor([encoded_user], dtype=torch.long, device=self.device)
        scores = self.model.score(users, selected_features, self._catalog_features)
        score_values = scores.reshape(-1).detach().cpu().numpy()

        results = self.catalog.copy()
        results["similarity_score"] = score_values
        results = results.loc[~results["product_id"].eq(selected_id)]
        return (
            results.sort_values("similarity_score", ascending=False, kind="mergesort")
            .head(k)
            .reset_index(drop=True)
        )


@lru_cache(maxsize=12)
def _cached_recommender(
    model_name: str,
    source: str,
    device: str,
    model_path: str,
    preprocessing_path: str,
) -> Recommender:
    return Recommender(
        model_name=model_name,
        source=source,
        device=device,
        model_path=model_path or None,
        preprocessing_path=preprocessing_path or None,
    )


def recommend_topk(
    selected_product_id: Any,
    user_id: Any = None,
    k: int = 3,
    model_name: str = "context_aware_two_tower",
    source: str = "notebook",
    device: str = "auto",
    model_path: str | Path | None = None,
    preprocessing_path: str | Path | None = None,
) -> pd.DataFrame:
    """Recommend Top-K products using any saved model artifact set."""
    model_id = normalize_model_name(model_name)
    source_id = _normalize_source(source)
    checkpoint = str(Path(model_path).expanduser().resolve()) if model_path else ""
    preprocessing = (
        str(Path(preprocessing_path).expanduser().resolve()) if preprocessing_path else ""
    )
    recommender = _cached_recommender(
        model_id, source_id, str(device), checkpoint, preprocessing
    )
    return recommender.recommend_topk(selected_product_id, user_id=user_id, k=k)


def recommend_top3(
    selected_product_id: Any,
    user_id: Any = None,
    model_name: str = "context_aware_two_tower",
    source: str = "notebook",
) -> pd.DataFrame:
    """Backward-compatible Top-3 function; model/source can select any saved run."""
    return recommend_topk(
        selected_product_id,
        user_id=user_id,
        k=3,
        model_name=model_name,
        source=source,
    )

