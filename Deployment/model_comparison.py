"""Train and compare four recommenders on the project interaction data.

Run:
    python Deployment/model_comparison.py

All trained models use the same chronological split, sequential positive
interaction pairs, catalog, validation metric, and full-catalog test metrics.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


META = ["product_id", "product_title", "category", "brand", "price_usd"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def vocab(series: pd.Series) -> dict[Any, int]:
    return {value: i + 1 for i, value in enumerate(sorted(series.dropna().unique()))}


def clean_title(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.replace(r"\bmodel\s*\d+\b", "", regex=True, case=False)
    )


def encode(series: pd.Series, mapping: dict[Any, int]) -> np.ndarray:
    return series.map(mapping).fillna(0).to_numpy(dtype=np.int64)


def make_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Previous positive product predicts the next positive product per user."""
    x = frame.loc[frame["liked"] == 1].copy()
    x = x.sort_values(["user_id", "dt"], kind="stable")
    grouped = x.groupby("user_id", sort=False)
    x["selected_product_id"] = grouped["product_id"].shift(1)
    x["selected_time"] = grouped["dt"].shift(1)
    x = x.loc[
        x["selected_product_id"].notna()
        & (x["selected_time"] < x["dt"])
    ].copy()
    x["selected_product_id"] = x["selected_product_id"].astype(frame["product_id"].dtype)
    x = x.loc[x["selected_product_id"] != x["product_id"]]
    x = x.rename(columns={"product_id": "target_product_id"})
    return x[
        ["user_id", "selected_product_id", "target_product_id", "selected_time", "dt"]
    ].reset_index(drop=True)


def encode_pairs(
    pairs: pd.DataFrame, user_vocab: dict[Any, int], row_of: dict[Any, int]
) -> dict[str, np.ndarray]:
    return {
        "users": encode(pairs["user_id"], user_vocab),
        "selected": pairs["selected_product_id"].map(row_of).to_numpy(dtype=np.int64),
        "target": pairs["target_product_id"].map(row_of).to_numpy(dtype=np.int64),
    }


def prepare(csv_path: Path, seed: int, device: torch.device) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    required = META + ["user_id", "liked", "timestamp"]
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if df[required].isna().any().any():
        raise ValueError("Required dataset columns contain missing values.")
    if not df["liked"].isin([0, 1]).all():
        raise ValueError("liked must contain only 0 and 1.")
    df["dt"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    df = df.sort_values("dt", kind="stable").reset_index(drop=True)

    # Match the main notebook: 70% past, 15% validation, 15% future test.
    cut1 = df["dt"].iloc[int(0.70 * len(df))]
    cut2 = df["dt"].iloc[int(0.85 * len(df))]
    train = df.loc[df["dt"] < cut1].copy()
    val = df.loc[(df["dt"] >= cut1) & (df["dt"] < cut2)].copy()
    test = df.loc[df["dt"] >= cut2].copy()

    rng = np.random.default_rng(seed)
    users = np.sort(train["user_id"].unique())
    products = np.sort(train["product_id"].unique())
    cold_users = set(rng.choice(users, size=max(1, len(users) // 10), replace=False))
    cold_products = set(
        rng.choice(products, size=max(1, len(products) // 10), replace=False)
    )
    fit = train.loc[
        ~train["user_id"].isin(cold_users)
        & ~train["product_id"].isin(cold_products)
    ].copy()
    catalog = (
        train[META]
        .drop_duplicates("product_id", keep="last")
        .sort_values("product_id")
        .reset_index(drop=True)
    )
    fit_catalog = fit[META].drop_duplicates("product_id", keep="last")
    user_vocab = vocab(fit["user_id"])
    product_vocab = vocab(fit_catalog["product_id"])
    category_vocab = vocab(fit_catalog["category"])
    brand_vocab = vocab(fit_catalog["brand"])

    tfidf = TfidfVectorizer(max_features=512, ngram_range=(1, 2), sublinear_tf=True)
    tfidf.fit(clean_title(fit_catalog["product_title"]))
    price_scaler = StandardScaler()
    price_scaler.fit(np.log1p(fit_catalog[["price_usd"]].to_numpy()))

    product_ids = encode(catalog["product_id"], product_vocab)
    category_ids = encode(catalog["category"], category_vocab)
    brand_ids = encode(catalog["brand"], brand_vocab)
    prices = price_scaler.transform(np.log1p(catalog[["price_usd"]].to_numpy()))
    titles = tfidf.transform(clean_title(catalog["product_title"])).toarray()
    dense = np.column_stack([prices, titles]).astype(np.float32)
    catalog_features = (
        torch.as_tensor(product_ids, dtype=torch.long, device=device),
        torch.as_tensor(category_ids, dtype=torch.long, device=device),
        torch.as_tensor(brand_ids, dtype=torch.long, device=device),
        torch.as_tensor(dense, dtype=torch.float32, device=device),
    )
    row_of = {product_id: row for row, product_id in enumerate(catalog["product_id"])}
    known_rows = np.flatnonzero(catalog["product_id"].isin(product_vocab).to_numpy())
    known_index = torch.as_tensor(known_rows, dtype=torch.long, device=device)
    known_features = tuple(x.index_select(0, known_index) for x in catalog_features)
    local_of = {int(row): i for i, row in enumerate(known_rows)}
    available = set(row_of)

    train_pairs = make_pairs(train)
    val_pairs = make_pairs(val)
    test_pairs = make_pairs(test)
    train_pairs = train_pairs.loc[
        train_pairs["user_id"].isin(user_vocab)
        & ~train_pairs["selected_product_id"].isin(cold_products)
        & ~train_pairs["target_product_id"].isin(cold_products)
        & train_pairs["selected_product_id"].isin(available)
        & train_pairs["target_product_id"].isin(available)
    ].reset_index(drop=True)
    val_pairs = val_pairs.loc[
        val_pairs["selected_product_id"].isin(available)
        & val_pairs["target_product_id"].isin(available)
    ].reset_index(drop=True)
    test_pairs = test_pairs.loc[
        test_pairs["selected_product_id"].isin(available)
        & test_pairs["target_product_id"].isin(available)
    ].reset_index(drop=True)
    if min(len(train_pairs), len(val_pairs), len(test_pairs)) == 0:
        raise ValueError("Train, validation, and test must each contain at least one pair.")

    tr = encode_pairs(train_pairs, user_vocab, row_of)
    tr["selected_local"] = np.asarray([local_of[int(i)] for i in tr["selected"]])
    tr["target_local"] = np.asarray([local_of[int(i)] for i in tr["target"]])
    va = encode_pairs(val_pairs, user_vocab, row_of)
    te = encode_pairs(test_pairs, user_vocab, row_of)
    print(
        f"Rows train/val/test: {len(train):,}/{len(val):,}/{len(test):,}; "
        f"pairs: {len(train_pairs):,}/{len(val_pairs):,}/{len(test_pairs):,}"
    )
    print(
        f"Fit users/products: {len(user_vocab):,}/{len(product_vocab):,}; "
        f"catalog: {len(catalog):,}; item dense features: {dense.shape[1]}"
    )
    return {
        "catalog": catalog,
        "catalog_features": catalog_features,
        "known_features": known_features,
        "train_pairs": train_pairs,
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
        "train": tr,
        "val": va,
        "test": te,
        "user_vocab": user_vocab,
        "product_vocab": product_vocab,
        "category_vocab": category_vocab,
        "brand_vocab": brand_vocab,
        "tfidf": tfidf,
        "price_scaler": price_scaler,
        "cold_users": cold_users,
        "cold_products": cold_products,
        "fit_rows": len(fit),
        "split_rows": (len(train), len(val), len(test)),
        "row_of": row_of,
    }


# Model 1: implicit matrix factorization, user ID -> candidate product ID.
class MatrixFactorization(nn.Module):
    def __init__(self, n_users: int, n_products: int, dim: int = 64):
        super().__init__()
        self.user = nn.Embedding(n_users + 1, dim, padding_idx=0)
        self.product = nn.Embedding(n_products + 1, dim, padding_idx=0)

    def score(self, users, selected, candidates):
        u = F.normalize(self.user(users), p=2, dim=-1)
        items = F.normalize(self.product(candidates[0]), p=2, dim=-1)
        return (u @ items.T) / 0.10


# Model 2: neural collaborative filtering with sampled-softmax training.
class NeuralCollaborativeFiltering(nn.Module):
    def __init__(self, n_users: int, n_products: int, dim: int = 16):
        super().__init__()
        self.user = nn.Embedding(n_users + 1, dim, padding_idx=0)
        self.product = nn.Embedding(n_products + 1, dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 5, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def _pair_score(self, u, s, c):
        return self.mlp(torch.cat([u, s, c, u * c, s * c], dim=-1)).squeeze(-1)

    def score_pairs(self, users, selected_ids, candidate_ids):
        u, s, c = self.user(users), self.product(selected_ids), self.product(candidate_ids)
        if c.ndim == 3:
            u = u.unsqueeze(1).expand_as(c)
            s = s.unsqueeze(1).expand_as(c)
        return self._pair_score(u, s, c)

    def score(self, users, selected, candidate_ids):
        u = self.user(users)
        s = self.product(selected[0])
        c = self.product(candidate_ids[0])
        u = u.unsqueeze(1).expand(-1, c.shape[0], -1)
        s = s.unsqueeze(1).expand(-1, c.shape[0], -1)
        c = c.unsqueeze(0).expand(users.shape[0], -1, -1)
        return self._pair_score(u, s, c)


# Model 3: content-only item-to-item tower; no user or product-ID embedding.
class ContentOnlyTower(nn.Module):
    def __init__(self, n_categories: int, n_brands: int, dense_dim: int, dim: int = 64):
        super().__init__()
        self.category = nn.Embedding(n_categories + 1, 16, padding_idx=0)
        self.brand = nn.Embedding(n_brands + 1, 8, padding_idx=0)
        self.item_mlp = nn.Sequential(
            nn.Linear(24 + dense_dim, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Dropout(0.15), nn.Linear(128, dim),
        )
        self.query_mlp = nn.Sequential(
            nn.Linear(dim, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Dropout(0.20), nn.Linear(128, dim),
        )

    def item(self, features):
        _, cats, brands, dense = features
        x = torch.cat([self.category(cats), self.brand(brands), dense], dim=-1)
        return F.normalize(self.item_mlp(x), p=2, dim=-1)

    def score(self, users, selected, candidates):
        query = F.normalize(self.query_mlp(self.item(selected)), p=2, dim=-1)
        items = self.item(candidates)
        return (query @ items.T) / 0.10


# Model 4: project's context-aware user + selected-product query tower.
class ContextAwareTwoTower(nn.Module):
    def __init__(
        self, n_users: int, n_products: int, n_categories: int, n_brands: int,
        dense_dim: int, dim: int = 64, temperature: float = 0.10,
    ):
        super().__init__()
        # Keep these layer names aligned with Deployment/model.py so this
        # model's saved state can be loaded by the deployment class.
        self.user_emb = nn.Embedding(n_users + 1, 32, padding_idx=0)
        self.prod_emb = nn.Embedding(n_products + 1, 32, padding_idx=0)
        self.cat_emb = nn.Embedding(n_categories + 1, 16, padding_idx=0)
        self.brand_emb = nn.Embedding(n_brands + 1, 8, padding_idx=0)
        self.item_mlp = nn.Sequential(
            nn.Linear(56 + dense_dim, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Dropout(0.15), nn.Linear(128, dim),
        )
        self.query_mlp = nn.Sequential(
            nn.Linear(32 + dim, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Dropout(0.20), nn.Linear(128, dim),
        )
        self.temperature = temperature

    def mask_ids(self, ids, probability):
        if self.training:
            mask = torch.rand(ids.shape, device=ids.device) < probability
            return ids.masked_fill(mask, 0)
        return ids

    def item(self, features):
        p, c, b, dense = features
        x = torch.cat(
            [self.prod_emb(self.mask_ids(p, 0.25)), self.cat_emb(c), self.brand_emb(b), dense],
            dim=-1,
        )
        return F.normalize(self.item_mlp(x), p=2, dim=-1)

    def score(self, users, selected, candidates):
        users = self.mask_ids(users, 0.35)
        q = torch.cat([self.user_emb(users), self.item(selected)], dim=-1)
        q = F.normalize(self.query_mlp(q), p=2, dim=-1)
        items = self.item(candidates)
        return (q @ items.T) / self.temperature


def take_rows(features, rows):
    return tuple(x.index_select(0, rows) for x in features)


def rank_metrics(ranks: np.ndarray) -> dict[str, float | int]:
    ranks = np.asarray(ranks, dtype=np.int64)
    hit1, hit3, hit10 = ranks <= 1, ranks <= 3, ranks <= 10
    return {
        "n": int(len(ranks)),
        "Hit@1": float(hit1.mean()),
        "Hit@3": float(hit3.mean()),
        "Recall@3": float(hit3.mean()),
        "Precision@3": float(hit3.mean() / 3),
        "NDCG@3": float(np.where(hit3, 1 / np.log2(ranks + 1), 0).mean()),
        "MRR": float((1 / ranks).mean()),
        "Hit@10": float(hit10.mean()),
    }


@torch.no_grad()
def evaluate(model, kind, pairs, features, batch_size, chunk_size, device):
    model.eval()
    users = torch.as_tensor(pairs["users"], dtype=torch.long, device=device)
    selected_rows = torch.as_tensor(pairs["selected"], dtype=torch.long, device=device)
    targets = torch.as_tensor(pairs["target"], dtype=torch.long, device=device)
    size = features[0].shape[0]
    ranks, loss_sum = [], 0.0
    for start in range(0, len(users), batch_size):
        end = min(start + batch_size, len(users))
        u, srows, target = users[start:end], selected_rows[start:end], targets[start:end]
        selected = take_rows(features, srows)
        if kind == "ncf":
            pieces = []
            for cstart in range(0, size, chunk_size):
                pieces.append(model.score(u, selected, (features[0][cstart:cstart + chunk_size],)))
            scores = torch.cat(pieces, dim=1)
        else:
            scores = model.score(u, selected, features)
        scores = scores.scatter(1, srows[:, None], float("-inf"))
        loss_sum += float(F.cross_entropy(scores, target, reduction="sum").item())
        target_score = scores.gather(1, target[:, None])
        ix = torch.arange(size, device=device)[None, :]
        higher = (scores > target_score) | ((scores == target_score) & (ix < target[:, None]))
        ranks.extend((1 + higher.sum(dim=1)).cpu().tolist())
    return loss_sum / len(users), rank_metrics(np.asarray(ranks, dtype=np.int64))


def train_model(name, kind, model, config, data, args, device, out_dir):
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    tr = data["train"]
    users = torch.as_tensor(tr["users"], dtype=torch.long, device=device)
    selected_local = torch.as_tensor(tr["selected_local"], dtype=torch.long, device=device)
    target_local = torch.as_tensor(tr["target_local"], dtype=torch.long, device=device)
    known = data["known_features"]
    candidates = known[0]
    history, best_state = [], None
    best_ndcg, best_epoch, wait = -float("inf"), 0, 0
    started = time.perf_counter()
    print(f"\n=== {name} ===")

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(users), device=device)
        loss_sum = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            u, sl, tl = users[batch], selected_local[batch], target_local[batch]
            optimizer.zero_grad(set_to_none=True)
            if kind == "ncf":
                # Uniform, without-replacement negatives from the known catalog.
                rand = torch.rand((len(batch), len(candidates)), device=device)
                rand.scatter_(1, sl[:, None], float("-inf"))
                rand.scatter_(1, tl[:, None], float("-inf"))
                neg_local = rand.topk(args.negative_samples, dim=1).indices
                selected_ids, target_ids = candidates[sl], candidates[tl]
                pos_logits = model.score_pairs(u, selected_ids, target_ids)[:, None]
                neg_logits = model.score_pairs(u, selected_ids, candidates[neg_local])
                logits = torch.cat([pos_logits, neg_logits], dim=1)
                loss = F.cross_entropy(
                    logits, torch.zeros(len(batch), dtype=torch.long, device=device)
                )
            else:
                selected = take_rows(known, sl)
                scores = model.score(u, selected, known)
                scores = scores.scatter(1, sl[:, None], float("-inf"))
                loss = F.cross_entropy(scores, tl)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch)

        val_loss, val_metrics = evaluate(
            model, kind, data["val"], data["catalog_features"],
            args.batch_size, args.candidate_chunk_size, device,
        )
        history.append({
            "model": name, "epoch": epoch, "train_loss": loss_sum / len(users),
            "validation_loss_full_catalog": val_loss,
            "val_hit_at_3": val_metrics["Hit@3"],
            "val_ndcg_at_3": val_metrics["NDCG@3"],
            "val_hit_at_10": val_metrics["Hit@10"],
        })
        print(
            f"epoch {epoch:02d}: train loss {loss_sum / len(users):.4f}; "
            f"val Hit@3 {val_metrics['Hit@3']:.5f}; "
            f"val NDCG@3 {val_metrics['NDCG@3']:.5f}"
        )
        if val_metrics["NDCG@3"] > best_ndcg + 1e-8:
            best_ndcg = float(val_metrics["NDCG@3"])
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                print(f"early stopping; restoring epoch {best_epoch}")
                break

    if best_state is None:
        raise RuntimeError(f"No checkpoint was produced for {name}.")
    model.load_state_dict(best_state)
    model.to(device)
    test_loss, test_metrics = evaluate(
        model, kind, data["test"], data["catalog_features"],
        args.batch_size, args.candidate_chunk_size, device,
    )
    elapsed = time.perf_counter() - started
    filename = name.lower().replace(" ", "_").replace("-", "_") + ".pt"
    torch.save(
        {"model_name": name, "model_config": config, "model_state": best_state},
        out_dir / filename,
    )
    result = {
        "model": name, "model_type": "trained", **test_metrics,
        "test_loss_full_catalog": test_loss,
        "best_epoch": best_epoch, "best_validation_NDCG@3": best_ndcg,
        "training_seconds": elapsed,
    }
    return result, history


def baseline_results(data):
    catalog = data["catalog"]
    tr, te = data["train"], data["test"]
    n_items = len(catalog)
    popularity = np.ones(n_items, dtype=np.float64)
    np.add.at(popularity, tr["target"], 1)
    popularity /= popularity.sum()
    categories = catalog["category"].to_numpy()
    transitions: dict[Any, np.ndarray] = {}
    for selected, target in zip(tr["selected"], tr["target"]):
        category = categories[selected]
        transitions.setdefault(category, np.zeros(n_items, dtype=np.float64))[target] += 1

    ranks_pop, ranks_category = [], []
    for selected, target in zip(te["selected"], te["target"]):
        def rank(scores):
            scores = scores.copy()
            scores[selected] = -np.inf
            target_score = scores[target]
            ix = np.arange(n_items)
            return int(1 + ((scores > target_score) | ((scores == target_score) & (ix < target))).sum())
        ranks_pop.append(rank(popularity))
        conditioned = transitions.get(categories[selected], np.zeros(n_items)) + 30 * popularity
        ranks_category.append(rank(conditioned))

    rows = []
    for name, ranks in [
        ("Global Popularity (baseline)", ranks_pop),
        ("Category-Conditioned Popularity (baseline)", ranks_category),
    ]:
        rows.append({
            "model": name, "model_type": "baseline",
            **rank_metrics(np.asarray(ranks, dtype=np.int64)),
            "test_loss_full_catalog": np.nan, "best_epoch": np.nan,
            "best_validation_NDCG@3": np.nan, "training_seconds": 0.0,
        })
    return rows


def get_args():
    deployment = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train four recommenders and compare full-catalog rankings."
    )
    parser.add_argument("--data-path", type=Path,
                        default=deployment.parent / "product_recommendation_dataset.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=deployment / "model_comparison_output")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--negative-samples", type=int, default=32)
    parser.add_argument("--candidate-chunk-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main():
    args = get_args()
    if min(args.epochs, args.patience, args.batch_size,
           args.negative_samples, args.candidate_chunk_size) < 1:
        raise ValueError("Epochs, patience, batch size, and sample counts must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but is unavailable.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = prepare(args.data_path, args.seed, device)
    nu, np_, nc, nb = (
        len(data["user_vocab"]), len(data["product_vocab"]),
        len(data["category_vocab"]), len(data["brand_vocab"]),
    )
    dense_dim = int(data["catalog_features"][3].shape[1])

    specs = [
        ("Matrix Factorization", "standard",
         MatrixFactorization(nu, np_, 64),
         {"num_users": nu, "num_products": np_, "embedding_dim": 64}),
        ("Neural Collaborative Filtering", "ncf",
         NeuralCollaborativeFiltering(nu, np_, 16),
         {"num_users": nu, "num_products": np_, "embedding_dim": 16,
          "negative_samples": args.negative_samples}),
        ("Content-Only Item-to-Item", "standard",
         ContentOnlyTower(nc, nb, dense_dim, 64),
         {"num_categories": nc, "num_brands": nb, "dense_dim": dense_dim,
          "embedding_dim": 64}),
        ("Context-Aware Two-Tower", "standard",
         ContextAwareTwoTower(nu, np_, nc, nb, dense_dim, 64, 0.10),
         {"num_users": nu, "num_products": np_, "num_categories": nc,
          "num_brands": nb, "dense_dim": dense_dim, "emb_dim": 64,
          "temperature": 0.10}),
    ]
    results, histories = [], []
    for name, kind, model, config in specs:
        result, history = train_model(
            name, kind, model, config, data, args, device, args.output_dir
        )
        results.append(result)
        histories.extend(history)
    results.extend(baseline_results(data))
    comparison = pd.DataFrame(results).sort_values(
        ["NDCG@3", "Hit@3"], ascending=False
    )
    comparison.to_csv(args.output_dir / "model_comparison.csv", index=False)
    pd.DataFrame(histories).to_csv(args.output_dir / "training_history.csv", index=False)
    joblib.dump(
        {
            "user_vocab": data["user_vocab"],
            "prod_vocab": data["product_vocab"],
            "cat_vocab": data["category_vocab"],
            "brand_vocab": data["brand_vocab"],
            "tfidf": data["tfidf"],
            "price_scaler": data["price_scaler"],
            "catalog": data["catalog"],
            "unknown_id": 0,
        },
        args.output_dir / "preprocessing.joblib",
    )
    metadata = {
        "task": "previous liked product and user predict next liked product",
        "data_path": str(args.data_path.resolve()),
        "device": str(device),
        "seed": args.seed,
        "row_split_train_validation_test": data["split_rows"],
        "fit_rows_after_cold_start_holdout": data["fit_rows"],
        "pair_counts_train_validation_test": [
            len(data["train_pairs"]), len(data["val_pairs"]), len(data["test_pairs"])
        ],
        "catalog_size": len(data["catalog"]),
        "known_product_count": np_,
        "dense_item_feature_count": dense_dim,
        "cold_user_count": len(data["cold_users"]),
        "cold_product_count": len(data["cold_products"]),
        "validation_selection_metric": "NDCG@3",
        "test_candidate_pool": "full catalog with selected product excluded",
        "ncf_training": f"sampled softmax with {args.negative_samples} uniform negatives",
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    columns = [
        "model", "model_type", "n", "Hit@1", "Hit@3", "Recall@3",
        "Precision@3", "NDCG@3", "MRR", "Hit@10", "best_epoch",
        "best_validation_NDCG@3", "training_seconds",
    ]
    print("\n=== Test comparison: higher ranking metrics are better ===")
    print(comparison[columns].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nSaved comparison and checkpoints under {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
