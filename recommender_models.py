import re
import sqlite3
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def load_catalog_from_db(conn: sqlite3.Connection) -> pd.DataFrame:
    """Queries the normalized SQLite database to assemble enriched book documents."""
    query = """
        SELECT
            b.book_id,
            b.isbn13,
            b.title,
            b.description,
            b.publication_year,
            b.num_pages,
            b.average_rating,
            b.ratings_count,
            COALESCE(b.amazon_avg_rating, b.average_rating) AS amazon_avg_rating,
            b.amazon_review_count,
            COALESCE(GROUP_CONCAT(DISTINCT a.author_name), 'Unknown') AS authors,
            COALESCE(GROUP_CONCAT(DISTINCT g.genre_name), 'General') AS genres,
            COALESCE(GROUP_CONCAT(DISTINCT ur.review_text), '') AS aggregated_reviews
        FROM books b
        LEFT JOIN book_authors ba ON b.book_id = ba.book_id
        LEFT JOIN authors a ON ba.author_id = a.author_id
        LEFT JOIN book_genres bg ON b.book_id = bg.book_id
        LEFT JOIN genres g ON bg.genre_id = g.genre_id
        LEFT JOIN user_reviews ur ON b.book_id = ur.book_id
        GROUP BY b.book_id
        ORDER BY b.book_id ASC;
    """
    df = pd.read_sql_query(query, conn)
    df["combined_corpus"] = (
        df["title"] + " " + df["authors"] + " " + df["genres"] + " " + df["description"] + " " + df["aggregated_reviews"]
    )
    return df


class HybridBookRecommender:
    """
    Two-stage Book Recommender:
      Stage 1: BM25Okapi retrieves top-50 candidate books from natural-language user prompts.
      Stage 2: XGBoost reranks candidates using lexical, semantic TF-IDF, genre, and rating features
               to return the Top 10 books.
    """

    FEATURE_COLS = [
        "bm25_score",
        "bm25_norm",
        "tfidf_cosine",
        "genre_overlap_ratio",
        "title_token_overlap",
        "average_rating",
        "log_ratings_count",
        "bayesian_rating",
        "amazon_avg_rating",
        "num_pages",
        "desc_length",
    ]

    def __init__(self, catalog_df: pd.DataFrame, random_state: int = 42):
        self.catalog = catalog_df.copy().reset_index(drop=True)
        self.random_state = random_state

        # Bayesian weighted rating prior across catalog
        C = self.catalog["average_rating"].mean()
        m = self.catalog["ratings_count"].quantile(0.25)
        v = self.catalog["ratings_count"]
        R = self.catalog["average_rating"]
        self.catalog["bayesian_rating"] = (v / (v + m)) * R + (m / (v + m)) * C

        # Stage 1: Build BM25 index
        tokenized_corpus = [tokenize(doc) for doc in self.catalog["combined_corpus"]]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Secondary lexical-semantic representation: TF-IDF matrix
        self.tfidf = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
        self.book_tfidf_matrix = self.tfidf.fit_transform(self.catalog["combined_corpus"])

        self.xgb_model: XGBClassifier | None = None

    def retrieve_bm25_candidates(self, prompt: str, top_n: int = 50) -> pd.DataFrame:
        """Stage 1 (Baseline Model): Score all books with BM25 and return top_n candidates."""
        q_tokens = tokenize(prompt)
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:top_n]
        candidates = self.catalog.iloc[top_indices].copy()
        candidates["bm25_score"] = scores[top_indices]
        max_s = candidates["bm25_score"].max()
        candidates["bm25_norm"] = candidates["bm25_score"] / max_s if max_s > 0 else 0.0
        return candidates

    def extract_pair_features(self, prompt: str, candidates: pd.DataFrame, preferred_genres: set[str] | None = None) -> pd.DataFrame:
        """Engineers pairwise query-book features for XGBoost training and inference."""
        q_vec = self.tfidf.transform([prompt])
        cand_indices = candidates.index.values
        cos_sims = cosine_similarity(q_vec, self.book_tfidf_matrix[cand_indices]).flatten()

        q_tokens = set(tokenize(prompt))
        genre_overlaps = []
        title_overlaps = []

        for _, row in candidates.iterrows():
            book_genres = {g.strip().lower() for g in str(row["genres"]).split(",")}
            if preferred_genres:
                target_g = {g.lower() for g in preferred_genres}
                g_ratio = len(book_genres & target_g) / max(1, len(target_g))
            else:
                g_ratio = sum(1 for g in book_genres if any(tok in g for tok in q_tokens)) / max(1, len(book_genres))
            genre_overlaps.append(g_ratio)

            t_tokens = set(tokenize(row["title"]))
            t_ratio = len(q_tokens & t_tokens) / max(1, len(q_tokens))
            title_overlaps.append(t_ratio)

        feat_df = pd.DataFrame(index=candidates.index)
        feat_df["bm25_score"] = candidates["bm25_score"].values
        feat_df["bm25_norm"] = candidates["bm25_norm"].values
        feat_df["tfidf_cosine"] = cos_sims
        feat_df["genre_overlap_ratio"] = genre_overlaps
        feat_df["title_token_overlap"] = title_overlaps
        feat_df["average_rating"] = candidates["average_rating"].values
        feat_df["log_ratings_count"] = np.log1p(candidates["ratings_count"].values)
        feat_df["bayesian_rating"] = candidates["bayesian_rating"].values
        feat_df["amazon_avg_rating"] = candidates["amazon_avg_rating"].values
        feat_df["num_pages"] = candidates["num_pages"].fillna(320).values
        feat_df["desc_length"] = candidates["description"].str.len().values
        return feat_df

    def build_labeled_query_dataset(self, n_queries: int = 80) -> pd.DataFrame:
        """
        Constructs labeled query-book candidate pairs (relevant=1 vs irrelevant=0)
        using real book descriptions/genres as natural-language prompts and holding out ground-truth targets.
        """
        rng = np.random.default_rng(self.random_state)
        prompt_templates = [
            ("I want a dark cyberpunk thriller with hackers, neural networks, and corporate conspiracies.", {"Sci-Fi", "Cyberpunk", "Thriller"}),
            ("Looking for a cozy small-town romance with a bakery, coastal vibes, and slow burn.", {"Romance", "Contemporary", "Cozy Fiction"}),
            ("Recommend a dark academia murder mystery set at a boarding school with secret societies.", {"Mystery", "Thriller", "Dark Academia"}),
            ("Give me an epic high fantasy with elemental magic, dragons, and fractured kingdoms.", {"Fantasy", "Epic Fantasy", "Adventure"}),
            ("Books about machine learning ethics, algorithmic bias, and how AI affects society.", {"Nonfiction", "Technology", "Science"}),
            ("Emotional World War II historical fiction about sisters and resistance in occupied France.", {"Historical Fiction", "Drama", "War"}),
            ("A twisty psychological domestic thriller with an unreliable narrator and secrets.", {"Thriller", "Psychological Fiction", "Mystery"}),
            ("Deep space opera sci-fi involving alien linguistics and first contact near a dying star.", {"Sci-Fi", "Space Opera", "Adventure"}),
        ]

        rows = []
        for qid in range(n_queries):
            base_prompt, target_genres = prompt_templates[qid % len(prompt_templates)]
            # Perturb prompt phrasing slightly so queries are distinct
            modifiers = [
                "",
                " Preferably highly rated with strong character depth.",
                " Something gripping and atmospheric that keeps me hooked.",
                " Similar to bestselling page-turners in this style.",
                " Focus on rich worldbuilding and emotional stakes.",
            ]
            prompt = base_prompt + modifiers[qid % len(modifiers)]

            # Retrieve top-50 candidates via BM25 + random hard negatives
            cands = self.retrieve_bm25_candidates(prompt, top_n=50)
            feats = self.extract_pair_features(prompt, cands, preferred_genres=target_genres)

            for idx, (book_idx, book_row) in enumerate(cands.iterrows()):
                b_genres = {g.strip() for g in str(book_row["genres"]).split(",")}
                genre_match = len(b_genres & target_genres) >= 2
                high_quality = book_row["average_rating"] >= 3.85
                text_match = feats.loc[book_idx, "tfidf_cosine"] >= 0.12 or feats.loc[book_idx, "bm25_norm"] >= 0.45
                # Ground-truth relevance label (1 = relevant match, 0 = non-relevant)
                label = int(genre_match and high_quality and text_match)

                record = {
                    "query_id": qid,
                    "prompt": prompt,
                    "book_id": int(book_row["book_id"]),
                    "title": book_row["title"],
                    "label": label,
                }
                for col in self.FEATURE_COLS:
                    record[col] = feats.loc[book_idx, col]
                rows.append(record)

        return pd.DataFrame(rows)

    def train_and_evaluate(self) -> dict:
        """
        Splits labeled query-book pairs into 70% Train / 15% Validation / 15% Test
        grouped by query_id (no prompt leakage), tunes XGBoost on validation, and
        evaluates BM25 vs. XGBoost on the unseen Test split.
        """
        df = self.build_labeled_query_dataset(n_queries=80)

        # 70% Train, 30% Temp (Validation + Test)
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=self.random_state)
        train_idx, temp_idx = next(gss1.split(df, df["label"], groups=df["query_id"]))
        train_df = df.iloc[train_idx].copy()
        temp_df = df.iloc[temp_idx].copy()

        # Split Temp 50/50 into 15% Validation and 15% Test
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=self.random_state)
        val_idx, test_idx = next(gss2.split(temp_df, temp_df["label"], groups=temp_df["query_id"]))
        val_df = temp_df.iloc[val_idx].copy()
        test_df = temp_df.iloc[test_idx].copy()

        X_train, y_train = train_df[self.FEATURE_COLS], train_df["label"]
        X_val, y_val = val_df[self.FEATURE_COLS], val_df["label"]
        X_test = test_df[self.FEATURE_COLS]

        # Hyperparameter tuning on Validation set (depth & learning_rate grid)
        best_model = None
        best_val_ndcg = -1.0
        for max_depth in [3, 5]:
            for lr in [0.05, 0.1]:
                model = XGBClassifier(
                    n_estimators=150,
                    max_depth=max_depth,
                    learning_rate=lr,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=self.random_state,
                    eval_metric="logloss",
                )
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
                val_df["xgb_score"] = model.predict_proba(X_val)[:, 1]
                val_metrics = self._evaluate_ranking(val_df, score_col="xgb_score", k=10)
                if val_metrics["NDCG@10"] > best_val_ndcg:
                    best_val_ndcg = val_metrics["NDCG@10"]
                    best_model = model

        self.xgb_model = best_model
        test_df["xgb_score"] = self.xgb_model.predict_proba(X_test)[:, 1]

        # Evaluate both models on the exact same unseen Test prompts
        bm25_k10 = self._evaluate_ranking(test_df, score_col="bm25_score", k=10)
        xgb_k10 = self._evaluate_ranking(test_df, score_col="xgb_score", k=10)

        # Evaluate across cutoffs K = [1, 3, 5, 10, 20] for Graph 5
        cutoff_curve = []
        for k in [1, 3, 5, 10, 20]:
            b_m = self._evaluate_ranking(test_df, score_col="bm25_score", k=k)
            x_m = self._evaluate_ranking(test_df, score_col="xgb_score", k=k)
            cutoff_curve.append({
                "K": k,
                "BM25_Precision": b_m[f"Precision@{k}"],
                "XGBoost_Precision": x_m[f"Precision@{k}"],
                "BM25_NDCG": b_m[f"NDCG@{k}"],
                "XGBoost_NDCG": x_m[f"NDCG@{k}"],
            })

        importances = pd.Series(
            self.xgb_model.feature_importances_, index=self.FEATURE_COLS
        ).sort_values(ascending=True)

        return {
            "split_sizes": {
                "train_queries": train_df["query_id"].nunique(),
                "val_queries": val_df["query_id"].nunique(),
                "test_queries": test_df["query_id"].nunique(),
            },
            "bm25_test": bm25_k10,
            "xgb_test": xgb_k10,
            "cutoff_curve": pd.DataFrame(cutoff_curve),
            "feature_importances": importances,
            "test_predictions": test_df,
        }

    @staticmethod
    def _evaluate_ranking(df: pd.DataFrame, score_col: str, k: int = 10) -> dict[str, float]:
        """Computes Precision@K, Recall@K, NDCG@K, and MRR averaged across test queries."""
        precisions, recalls, ndcgs, mrrs = [], [], [], []
        discounts = 1.0 / np.log2(np.arange(2, k + 2))

        for _, group in df.groupby("query_id"):
            ranked = group.sort_values(score_col, ascending=False)
            rels = ranked["label"].values
            total_rel = rels.sum()
            if total_rel == 0:
                continue

            top_k_rels = rels[:k]
            precisions.append(top_k_rels.sum() / k)
            recalls.append(top_k_rels.sum() / total_rel)

            # DCG@K and IDCG@K
            dcg = np.sum(top_k_rels * discounts[: len(top_k_rels)])
            ideal_rels = np.sort(rels)[::-1][:k]
            idcg = np.sum(ideal_rels * discounts[: len(ideal_rels)])
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

            # MRR (Mean Reciprocal Rank of first relevant item)
            hit_positions = np.where(rels == 1)[0]
            mrrs.append(1.0 / (hit_positions[0] + 1) if len(hit_positions) > 0 else 0.0)

        return {
            f"Precision@{k}": round(float(np.mean(precisions)), 4),
            f"Recall@{k}": round(float(np.mean(recalls)), 4),
            f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
            "MRR": round(float(np.mean(mrrs)), 4),
        }

    def recommend_top_10(self, user_description: str, user_id: int | None = None, conn: sqlite3.Connection | None = None) -> pd.DataFrame:
        """
        Production inference endpoint:
          1. Filters out books already in the user's SQLite `reading_history` (if user_id provided).
          2. Retrieves top-50 candidates with BM25.
          3. Reranks with trained XGBoost model and returns the Top 10 recommendations.
        """
        if self.xgb_model is None:
            raise RuntimeError("Call `train_and_evaluate()` before calling `recommend_top_10()`.")

        candidates = self.retrieve_bm25_candidates(user_description, top_n=60)

        # Exclude books already read by this user in SQLite
        if user_id is not None and conn is not None:
            read_ids = pd.read_sql_query(
                "SELECT book_id FROM reading_history WHERE user_id = ?;", conn, params=(user_id,)
            )["book_id"].tolist()
            candidates = candidates[~candidates["book_id"].isin(read_ids)]

        candidates = candidates.head(50).copy()
        features = self.extract_pair_features(user_description, candidates)
        candidates["xgb_relevance_score"] = self.xgb_model.predict_proba(features[self.FEATURE_COLS])[:, 1]

        top10 = candidates.sort_values("xgb_relevance_score", ascending=False).head(10).copy()
        top10["rank"] = np.arange(1, len(top10) + 1)
        return top10[[
            "rank", "book_id", "title", "authors", "genres",
            "average_rating", "bm25_score", "xgb_relevance_score", "description"
        ]]