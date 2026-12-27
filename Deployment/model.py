"""Model definitions and checkpoint compatibility for recommendation inference."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTowerModel(nn.Module):
    """Context-aware two-tower model used by the recommendation notebooks."""

    def __init__(
        self,
        num_users: int,
        num_products: int,
        num_categories: int,
        num_brands: int,
        dense_dim: int,
        emb_dim: int = 64,
        temperature: float = 0.10,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.user_emb = nn.Embedding(num_users + 1, 32, padding_idx=0)
        self.prod_emb = nn.Embedding(num_products + 1, 32, padding_idx=0)
        self.cat_emb = nn.Embedding(num_categories + 1, 16, padding_idx=0)
        self.brand_emb = nn.Embedding(num_brands + 1, 8, padding_idx=0)
        self.item_mlp = nn.Sequential(
            nn.Linear(56 + dense_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, emb_dim),
        )
        self.query_mlp = nn.Sequential(
            nn.Linear(32 + emb_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, emb_dim),
        )

    @staticmethod
    def _mask_ids(ids: torch.Tensor, probability: float, training: bool) -> torch.Tensor:
        if not training:
            return ids
        return ids.masked_fill(torch.rand(ids.shape, device=ids.device) < probability, 0)

    def forward_item(
        self,
        product_id: torch.Tensor,
        category_id: torch.Tensor,
        brand_id: torch.Tensor,
        dense_features: torch.Tensor,
    ) -> torch.Tensor:
        product_vector = self.prod_emb(self._mask_ids(product_id, 0.25, self.training))
        item_input = torch.cat(
            [product_vector, self.cat_emb(category_id), self.brand_emb(brand_id), dense_features],
            dim=-1,
        )
        return F.normalize(self.item_mlp(item_input), p=2, dim=-1)

    def forward_user(
        self, user_id: torch.Tensor, selected_features: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        user_vector = self.user_emb(self._mask_ids(user_id, 0.35, self.training))
        selected_vector = self.forward_item(*selected_features)
        return F.normalize(
            self.query_mlp(torch.cat([user_vector, selected_vector], dim=-1)),
            p=2,
            dim=-1,
        )

    def score(
        self,
        user_ids: torch.Tensor,
        selected_features: tuple[torch.Tensor, ...],
        candidate_features: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        query = self.forward_user(user_ids, selected_features)
        candidates = self.forward_item(*candidate_features)
        return (query @ candidates.T) / self.temperature

    def forward(
        self,
        user_id: torch.Tensor,
        selected_features: tuple[torch.Tensor, ...],
        candidate_features: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        return self.score(user_id, selected_features, candidate_features)


class MatrixFactorizationModel(nn.Module):
    """User and product ID embedding recommender."""

    def __init__(
        self, num_users: int, num_products: int, emb_dim: int = 64, temperature: float = 0.10
    ) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(num_users + 1, emb_dim, padding_idx=0)
        self.prod_emb = nn.Embedding(num_products + 1, emb_dim, padding_idx=0)
        self.temperature = temperature

    def score(
        self,
        user_ids: torch.Tensor,
        selected_features: tuple[torch.Tensor, ...],
        candidate_features: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        user_vector = F.normalize(self.user_emb(user_ids), p=2, dim=-1)
        item_vector = F.normalize(self.prod_emb(candidate_features[0]), p=2, dim=-1)
        return (user_vector @ item_vector.T) / self.temperature


class NeuralCollaborativeFilteringModel(nn.Module):
    """NCF model that scores user, selected product, and candidate product IDs."""

    def __init__(self, num_users: int, num_products: int, emb_dim: int = 16) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(num_users + 1, emb_dim, padding_idx=0)
        self.prod_emb = nn.Embedding(num_products + 1, emb_dim, padding_idx=0)
        self.scorer = nn.Sequential(
            nn.Linear(emb_dim * 5, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def score(
        self,
        user_ids: torch.Tensor,
        selected_features: tuple[torch.Tensor, ...],
        candidate_features: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        users = self.user_emb(user_ids).unsqueeze(1)
        selected = self.prod_emb(selected_features[0]).unsqueeze(1)
        candidates = self.prod_emb(candidate_features[0]).unsqueeze(0)
        users, selected, candidates = torch.broadcast_tensors(
            users, selected, candidates
        )
        values = torch.cat(
            [users, selected, candidates, users * candidates, selected * candidates],
            dim=-1,
        )
        return self.scorer(values).squeeze(-1)

    def score_pairs(
        self,
        user_ids: torch.Tensor,
        selected_product_ids: torch.Tensor,
        candidate_product_ids: torch.Tensor,
    ) -> torch.Tensor:
        users = self.user_emb(user_ids)
        selected = self.prod_emb(selected_product_ids)
        candidates = self.prod_emb(candidate_product_ids)
        if candidates.ndim == 3:
            users = users.unsqueeze(1).expand_as(candidates)
            selected = selected.unsqueeze(1).expand_as(candidates)
        values = torch.cat(
            [users, selected, candidates, users * candidates, selected * candidates],
            dim=-1,
        )
        return self.scorer(values).squeeze(-1)


class ContentOnlyItemToItemModel(nn.Module):
    """Content-only item tower and selected-item query tower."""

    def __init__(
        self,
        num_categories: int,
        num_brands: int,
        dense_dim: int,
        emb_dim: int = 64,
        temperature: float = 0.10,
    ) -> None:
        super().__init__()
        self.cat_emb = nn.Embedding(num_categories + 1, 16, padding_idx=0)
        self.brand_emb = nn.Embedding(num_brands + 1, 8, padding_idx=0)
        self.item_mlp = nn.Sequential(
            nn.Linear(24 + dense_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, emb_dim),
        )
        self.query_mlp = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, emb_dim),
        )
        self.temperature = temperature

    def forward_item(
        self,
        product_id: torch.Tensor,
        category_id: torch.Tensor,
        brand_id: torch.Tensor,
        dense_features: torch.Tensor,
    ) -> torch.Tensor:
        features = torch.cat(
            [self.cat_emb(category_id), self.brand_emb(brand_id), dense_features], dim=-1
        )
        return F.normalize(self.item_mlp(features), p=2, dim=-1)

    def score(
        self,
        user_ids: torch.Tensor,
        selected_features: tuple[torch.Tensor, ...],
        candidate_features: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        selected_vector = self.forward_item(*selected_features)
        query = F.normalize(self.query_mlp(selected_vector), p=2, dim=-1)
        candidates = self.forward_item(*candidate_features)
        return (query @ candidates.T) / self.temperature


_MODEL_ALIASES = {
    "context_aware_two_tower": "context_aware_two_tower",
    "two_tower": "context_aware_two_tower",
    "content_aware_two_tower": "context_aware_two_tower",
    "context-aware two-tower": "context_aware_two_tower",
    "matrix_factorization": "matrix_factorization",
    "matrix factorization": "matrix_factorization",
    "neural_collaborative_filtering": "neural_collaborative_filtering",
    "neural collaborative filtering": "neural_collaborative_filtering",
    "ncf": "neural_collaborative_filtering",
    "content_only_item_to_item": "content_only_item_to_item",
    "content-only item-to-item": "content_only_item_to_item",
    "content_only": "content_only_item_to_item",
}


def normalize_model_name(name: str) -> str:
    """Normalize a folder, filename, or display name to a supported model ID."""
    normalized = str(name).strip().lower().replace(".pt", "")
    normalized = normalized.replace("-", "_")
    if normalized in _MODEL_ALIASES:
        return _MODEL_ALIASES[normalized]
    normalized_display = str(name).strip().lower()
    if normalized_display in _MODEL_ALIASES:
        return _MODEL_ALIASES[normalized_display]
    raise ValueError(
        f"Unknown model {name!r}. Choose one of: context_aware_two_tower, "
        "matrix_factorization, neural_collaborative_filtering, content_only_item_to_item."
    )


def _state_kind_hint(state: Mapping[str, Any]) -> str | None:
    keys = tuple(str(key).removeprefix("module.") for key in state)
    if any(key.startswith("scorer.") or key.startswith("mlp.") for key in keys):
        return "neural_collaborative_filtering"
    if any(key.startswith(("cat_emb.", "category.")) for key in keys):
        if any(key.startswith(("item_mlp.", "query_mlp.")) for key in keys):
            return "content_only_item_to_item"
    if any(key.startswith("user_emb.") for key in keys) and any(
        key.startswith(("item_mlp.", "prod_emb.")) for key in keys
    ):
        return "context_aware_two_tower"
    if any(key.startswith(("user.", "user_emb.")) for key in keys):
        return "matrix_factorization"
    return None


def infer_model_kind(
    checkpoint: Mapping[str, Any], checkpoint_path: str | Path | None = None
) -> str:
    """Infer model type from checkpoint metadata, architecture config, or filename."""
    config = checkpoint.get("model_config", {})
    checkpoint_name = checkpoint.get("model_name")
    for candidate in (checkpoint_name, Path(checkpoint_path).stem if checkpoint_path else None):
        if candidate:
            try:
                return normalize_model_name(str(candidate))
            except ValueError:
                pass

    if isinstance(config, Mapping):
        keys = set(config)
        if {"num_users", "num_products", "num_categories", "num_brands", "dense_dim"} <= keys:
            return "context_aware_two_tower"
        if {"num_categories", "num_brands", "dense_dim"} <= keys:
            return "content_only_item_to_item"
        if "negative_samples" in keys:
            return "neural_collaborative_filtering"
        if (
            {"num_users", "num_products"} <= keys
            and "temperature" not in keys
            and int(config.get("emb_dim", config.get("embedding_dim", 0))) == 16
        ):
            # The standalone NCF notebook config has a 16-D embedding and no
            # temperature; the matrix-factorization notebook includes one.
            return "neural_collaborative_filtering"
        if {"num_users", "num_products"} <= keys:
            return "matrix_factorization"

    state = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))
    if isinstance(state, Mapping):
        hint = _state_kind_hint(state)
        if hint:
            return hint
    raise ValueError("Could not identify the recommender architecture in this checkpoint.")


def _remap_state_keys(state: Mapping[str, Any], kind: str) -> dict[str, Any]:
    """Accept both notebook names and standalone comparison-script names."""
    mapped: dict[str, Any] = {}
    prefixes = {
        "matrix_factorization": (
            ("user.", "user_emb."),
            ("product.", "prod_emb."),
        ),
        "neural_collaborative_filtering": (
            ("user.", "user_emb."),
            ("product.", "prod_emb."),
            ("mlp.", "scorer."),
        ),
        "content_only_item_to_item": (
            ("category.", "cat_emb."),
            ("brand.", "brand_emb."),
        ),
        "context_aware_two_tower": (),
    }[kind]
    for original_key, value in state.items():
        key = str(original_key).removeprefix("module.")
        for old, new in prefixes:
            if key.startswith(old):
                key = new + key[len(old):]
                break
        mapped[key] = value
    return mapped


def build_model(kind: str, config: Mapping[str, Any]) -> nn.Module:
    """Create a model from either notebook or script checkpoint config."""
    kind = normalize_model_name(kind)
    emb_dim = int(config.get("emb_dim", config.get("embedding_dim", 64)))
    if kind == "context_aware_two_tower":
        return TwoTowerModel(
            num_users=int(config["num_users"]),
            num_products=int(config["num_products"]),
            num_categories=int(config["num_categories"]),
            num_brands=int(config["num_brands"]),
            dense_dim=int(config["dense_dim"]),
            emb_dim=emb_dim,
            temperature=float(config.get("temperature", 0.10)),
        )
    if kind == "matrix_factorization":
        return MatrixFactorizationModel(
            num_users=int(config["num_users"]),
            num_products=int(config["num_products"]),
            emb_dim=emb_dim,
            temperature=float(config.get("temperature", 0.10)),
        )
    if kind == "neural_collaborative_filtering":
        return NeuralCollaborativeFilteringModel(
            num_users=int(config["num_users"]),
            num_products=int(config["num_products"]),
            emb_dim=emb_dim,
        )
    return ContentOnlyItemToItemModel(
        num_categories=int(config["num_categories"]),
        num_brands=int(config["num_brands"]),
        dense_dim=int(config["dense_dim"]),
        emb_dim=emb_dim,
        temperature=float(config.get("temperature", 0.10)),
    )


def load_model_checkpoint(
    checkpoint: Mapping[str, Any], checkpoint_path: str | Path | None = None
) -> tuple[nn.Module, str]:
    """Instantiate and load a notebook or model_comparison.py checkpoint."""
    kind = infer_model_kind(checkpoint, checkpoint_path)
    config = checkpoint.get("model_config")
    if not isinstance(config, Mapping):
        raise ValueError("Checkpoint is missing its model_config dictionary.")
    state = checkpoint.get("model_state", checkpoint.get("state_dict"))
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint is missing its model_state dictionary.")
    model = build_model(kind, config)
    model.load_state_dict(_remap_state_keys(state, kind), strict=True)
    model.eval()
    return model, kind

