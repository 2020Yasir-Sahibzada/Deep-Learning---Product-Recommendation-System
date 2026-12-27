# Product Recommendation Project

This folder contains the model code, comparison script, inference example, and saved recommendation experiment results. The project predicts a user's next liked product from their previous liked product and, for some models, their user ID.

## Work completed

Four recommendation approaches have been implemented and evaluated:

- [Matrix Factorization](../Matrix_Factorization_Model.ipynb) learns user and product ID embeddings.
- [Neural Collaborative Filtering](../Neural_Collaborative_Filtering_Model.ipynb) scores a user, selected product, and candidate product together with an MLP.
- [Content-Only Item-to-Item](../Content_Only_Item_to_Item_Model.ipynb) uses product category, brand, price, and title text without user ID embeddings.
- [Context-Aware Two-Tower](../Deep_Learning_Context_Aware_Two_Tower_Architecture.ipynb) combines the user ID and previously liked product into a query vector, then ranks catalog item vectors built from product IDs and metadata.

Each model notebook covers data inspection, a chronological split, sequential training pairs, feature preparation, training, ranking metrics, popularity baselines, cold-start cohorts, and Top-3 recommendation examples. All four notebooks save checkpoints, preprocessing objects, training histories, test metrics, and cold-start metrics under `individual_model_outputs/`.

[Compare_Independent_Recommendation_Models.ipynb](../Compare_Independent_Recommendation_Models.ipynb) combines those three independent model results with the context-aware and baseline results from the script comparison. It writes `individual_model_outputs/final_model_comparison.csv` when run.

## Data and evaluation

The dataset at [product_recommendation_dataset.csv](../product_recommendation_dataset.csv) is synthetic. It contains 100,000 interactions, 2,000 users, and 1,000 products. Each positive interaction is ordered by timestamp; the previous liked product is used as context and the next liked product is the target.

The notebooks use a 70% train, 15% validation, and 15% test chronological split. They hold out 10% of training-period users and products from fitting to inspect cold-start behavior. The saved test results contain 5,085 sequential queries, ranked against the 1,000-product catalog with the selected product excluded. Since each query has one relevant target, Hit@3 and Recall@3 are equal, and Precision@3 is Hit@3 divided by three.

### Latest independent notebook results

The table below summarizes the saved test metrics in `individual_model_outputs/`. Popularity rows are shared reference baselines.

| Model | Type | Hit@3 | NDCG@3 | Hit@10 |
| --- | --- | ---: | ---: | ---: |
| Context-Aware Two-Tower | Trained | 0.01121 | 0.00789 | 0.03186 |
| Content-Only Item-to-Item | Trained | 0.01003 | 0.00729 | 0.02930 |
| Category-Conditioned Popularity | Baseline | 0.00944 | 0.00650 | 0.03029 |
| Global Popularity | Baseline | 0.00747 | 0.00530 | 0.02753 |
| Neural Collaborative Filtering | Trained | 0.00688 | 0.00505 | 0.01967 |
| Matrix Factorization | Trained | 0.00256 | 0.00182 | 0.00865 |

In these notebook results, the context-aware two-tower has the strongest trained-model Hit@3 and NDCG@3. The category-conditioned popularity baseline has the highest Hit@10 among the listed methods. These are results on synthetic data and should be treated as experiment results, not evidence of real-customer performance.

For the context-aware model, the held-out unseen-target cohort has 451 queries and Hit@3 of 0.00000. The content features allow a cold product to be represented, but the saved run did not retrieve any unseen target in its first three recommendations.

## Saved outputs

- `individual_model_outputs/content_aware_two_tower/`: context-aware two-tower checkpoint, preprocessing, history, test metrics, and cold-start metrics.
- `individual_model_outputs/matrix_factorization/`, `individual_model_outputs/neural_collaborative_filtering/`, and `individual_model_outputs/content_only_item_to_item/`: corresponding artifacts for the other three notebook models.
- `model_comparison_output/`: output of the standalone, shared-pipeline comparison script, including model checkpoints, preprocessing, training history, run metadata, and `model_comparison.csv`.
- `model.py`: PyTorch `TwoTowerModel` definition.
- `inference.py`: Top-3 inference implementation for the context-aware model.
- `model_comparison.py`: standalone four-model training and comparison script.
- `requirements.txt`: Python dependencies.

The standalone script comparison is a separate run from the notebook exports, so its exact scores differ. Its `model_comparison.csv` is the record for that run; it evaluates all four trained models with a shared pipeline and the same test queries.

## Run the standalone model comparison

From PowerShell:

```powershell
cd "D:\Deep Learning Project\Deployment"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python model_comparison.py
```

The script trains Matrix Factorization, Neural Collaborative Filtering, Content-Only Item-to-Item, and Context-Aware Two-Tower models. It also scores global-popularity and category-conditioned-popularity baselines. The defaults use seed 42, up to 15 epochs, early stopping, batch size 128, and automatic CUDA/CPU selection.

The script writes results and checkpoints to `model_comparison_output/`. Use `python model_comparison.py --help` to see its options.

## Run Top-K inference

`inference.py` loads the checkpoint and preprocessing files directly from the selected artifact folder. It supports all four individual notebook exports, all four checkpoints in `model_comparison_output/`, and the earlier context-aware export in the project-level `Output/` folder. Unknown users map to the unknown-user index. The selected product must be present in that run's saved catalog.

From the `Deployment` folder, run the smoke check and examples:

```powershell
python verify.py
python test.py --model context_aware_two_tower --source notebook
python test.py --model matrix_factorization --source notebook
python test.py --model neural_collaborative_filtering --source notebook
python test.py --model content_only_item_to_item --source notebook
python test.py --model context_aware_two_tower --source comparison
```

`verify.py` discovers every `.pt` file under `individual_model_outputs/` and loads it with the sibling `preprocessing.joblib`. The default `test.py` command uses the latest context-aware notebook export and the first catalog item. Pass `--product-id`, `--user-id`, and `--top-k` to choose the query. In Python, use `recommend_top3(selected_product_id, user_id, model_name=..., source=...)` or `recommend_topk(...)` from `inference.py`.

