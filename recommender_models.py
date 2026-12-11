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
            COALESCE(GROUP_CONCAT(DISTINCT g.genre_name), 'General') AS genres
        FROM books b
        LEFT JOIN book_authors ba ON b.book_id = ba.book_id
        LEFT JOIN authors a ON ba.author_id = a.author_id
        LEFT JOIN book_genres bg ON b.book_id = bg.book_id
        LEFT JOIN genres g ON bg.genre_id = g.genre_id
        GROUP BY b.book_id
        ORDER BY b.book_id ASC;
    """
    df = pd.read_sql_query(query, conn)
    df["combined_corpus"] = (
        df["title"] + " " + df["authors"] + " " + df["genres"] + " " + df["description"]
    )
    return df


class HybridBookRecommender:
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

    def __init__(self, catalog_df: pd.DataFrame, conn: sqlite3.Connection | None = None, random_state: int = 42):
        self.catalog = catalog_df.copy().reset_index(drop=True)
        self.conn = conn
        self.random_state = random_state

        C = self.catalog["average_rating"].mean()
        m = self.catalog["ratings_count"].quantile(0.25)
        v = self.catalog["ratings_count"]
        R = self.catalog["average_rating"]
        self.catalog["bayesian_rating"] = (v / (v + m)) * R + (m / (v + m)) * C

        tokenized_corpus = [tokenize(doc) for doc in self.catalog["combined_corpus"]]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.tfidf = TfidfVectorizer(stop_words="english", max_features=8000, ngram_range=(1, 2))
        self.book_tfidf_matrix = self.tfidf.fit_transform(self.catalog["combined_corpus"])
        self.xgb_model: XGBClassifier | None = None

    def retrieve_bm25_candidates(self, prompt: str, top_n: int = 50) -> pd.DataFrame:
        q_tokens = tokenize(prompt)
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:top_n]
        candidates = self.catalog.iloc[top_indices].copy()
        candidates["bm25_score"] = scores[top_indices]
        max_s = candidates["bm25_score"].max()
        candidates["bm25_norm"] = candidates["bm25_score"] / max_s if max_s > 0 else 0.0
        return candidates

    def extract_pair_features(self, prompt: str, candidates: pd.DataFrame) -> pd.DataFrame:
        q_vec = self.tfidf.transform([prompt])
        cand_indices = candidates.index.values
        cos_sims = cosine_similarity(q_vec, self.book_tfidf_matrix[cand_indices]).flatten()

        q_tokens = set(tokenize(prompt))
        genre_overlaps, title_overlaps = [], []

        for _, row in candidates.iterrows():
            book_genres = {g.strip().lower() for g in str(row["genres"]).split(",")}
            g_ratio = sum(1 for g in book_genres if any(tok in g for tok in q_tokens)) / max(1, len(book_genres))
            genre_overlaps.append(g_ratio)

            t_tokens = set(tokenize(row["title"]))
            title_overlaps.append(len(q_tokens & t_tokens) / max(1, len(q_tokens)))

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

    def build_real_reader_benchmark(self, max_users: int = 80) -> pd.DataFrame:
        """
        Builds a leak-free ranking benchmark from real reader 5-star ratings in SQLite:
          - Each distinct reader is one unique query_id (zero repeated prompts across Train/Val/Test).
          - Seed 5-star books form the reader's natural-language preference prompt.
          - Held-out 5-star books (never used in the prompt) serve as ground-truth relevant=1 labels.
        """
        if self.conn is None:
            raise RuntimeError("SQLite connection required to build real reader benchmark.")

        rh = pd.read_sql_query(
            "SELECT user_id, book_id, user_rating FROM reading_history WHERE user_rating >= 4.0;",
            self.conn,
        )
        book_lookup = self.catalog.set_index("book_id")
        rows = []
        qid = 0

        for uid, grp in rh.groupby("user_id"):
            five_star = grp[grp["user_rating"] >= 5.0]["book_id"].tolist()
            if len(five_star) < 4:
                continue

            # Split reader's 5-star books: first 2 build the prompt, remaining are held-out targets
            seed_ids = five_star[:2]
            target_ids = set(five_star[2:])

            seed_genres, seed_snippets = [], []
            for bid in seed_ids:
                if bid in book_lookup.index:
                    b = book_lookup.loc[bid]
                    seed_genres.extend(str(b["genres"]).split(","))
                    words = tokenize(b["description"])[:18]
                    seed_snippets.append(" ".join(words))

            top_genres = ", ".join(list(dict.fromkeys([g.strip() for g in seed_genres if g.strip()]))[:4])
            prompt = f"Books like {top_genres}: {' '.join(seed_snippets)}"

            # Retrieve top-50 BM25 candidates (excluding seed books) + ensure at least 1 held-out target is in pool
            cands = self.retrieve_bm25_candidates(prompt, top_n=60)
            cands = cands[~cands["book_id"].isin(seed_ids)].head(50).copy()

            # Inject any missed held-out target books so every query has true positive labels
            missing_targets = [tid for tid in target_ids if tid not in set(cands["book_id"]) and tid in book_lookup.index]
            if missing_targets:
                extra = self.catalog[self.catalog["book_id"].isin(missing_targets[:3])].copy()
                q_tokens = tokenize(prompt)
                all_scores = self.bm25.get_scores(q_tokens)
                extra["bm25_score"] = all_scores[extra.index]
                max_s = max(cands["bm25_score"].max(), extra["bm25_score"].max(), 1e-6)
                extra["bm25_norm"] = extra["bm25_score"] / max_s
                cands = pd.concat([cands.iloc[: 50 - len(extra)], extra])

            feats = self.extract_pair_features(prompt, cands)
            for idx, book_row in cands.iterrows():
                rec = {
                    "query_id": qid,
                    "user_id": int(uid),
                    "prompt": prompt,
                    "book_id": int(book_row["book_id"]),
                    "label": int(int(book_row["book_id"]) in target_ids),
                }
                for col in self.FEATURE_COLS:
                    rec[col] = feats.loc[idx, col]
                rows.append(rec)

            qid += 1
            if qid >= max_users:
                break

        return pd.DataFrame(rows)

    def train_and_evaluate(self) -> dict:
        df = self.build_real_reader_benchmark(max_users=80)

        # 70% Train / 15% Validation / 15% Test grouped by unique reader query_id
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=self.random_state)
        train_idx, temp_idx = next(gss1.split(df, df["label"], groups=df["query_id"]))
        train_df, temp_df = df.iloc[train_idx].copy(), df.iloc[temp_idx].copy()

        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=self.random_state)
        val_idx, test_idx = next(gss2.split(temp_df, temp_df["label"], groups=temp_df["query_id"]))
        val_df, test_df = temp_df.iloc[val_idx].copy(), temp_df.iloc[test_idx].copy()

        X_train, y_train = train_df[self.FEATURE_COLS], train_df["label"]
        X_val, y_val = val_df[self.FEATURE_COLS], val_df["label"]
        X_test = test_df[self.FEATURE_COLS]

        # Handle class imbalance (few 5-star targets per 50 candidates)
        pos_weight = max(1.0, (y_train == 0).sum() / max(1, (y_train == 1).sum()))

        best_model, best_val_ndcg = None, -1.0
        for max_depth in [3, 4]:
            for lr in [0.03, 0.08]:
                model = XGBClassifier(
                    n_estimators=120,
                    max_depth=max_depth,
                    learning_rate=lr,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    scale_pos_weight=pos_weight,
                    random_state=self.random_state,
                    eval_metric="logloss",
                )
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
                val_df["xgb_score"] = model.predict_proba(X_val)[:, 1]
                val_m = self._evaluate_ranking(val_df, score_col="xgb_score", k=10)
                if val_m["NDCG@10"] > best_val_ndcg:
                    best_val_ndcg = val_m["NDCG@10"]
                    best_model = model

        self.xgb_model = best_model
        test_df["xgb_score"] = self.xgb_model.predict_proba(X_test)[:, 1]

        bm25_k10 = self._evaluate_ranking(test_df, score_col="bm25_score", k=10)
        xgb_k10 = self._evaluate_ranking(test_df, score_col="xgb_score", k=10)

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

        importances = pd.Series(self.xgb_model.feature_importances_, index=self.FEATURE_COLS).sort_values(ascending=True)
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
        }

    @staticmethod
    def _evaluate_ranking(df: pd.DataFrame, score_col: str, k: int = 10) -> dict[str, float]:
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

            dcg = np.sum(top_k_rels * discounts[: len(top_k_rels)])
            ideal_rels = np.sort(rels)[::-1][:k]
            idcg = np.sum(ideal_rels * discounts[: len(ideal_rels)])
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

            hits = np.where(rels == 1)[0]
            mrrs.append(1.0 / (hits[0] + 1) if len(hits) > 0 else 0.0)

        return {
            f"Precision@{k}": round(float(np.mean(precisions)), 4) if precisions else 0.0,
            f"Recall@{k}": round(float(np.mean(recalls)), 4) if recalls else 0.0,
            f"NDCG@{k}": round(float(np.mean(ndcgs)), 4) if ndcgs else 0.0,
            "MRR": round(float(np.mean(mrrs)), 4) if mrrs else 0.0,
        }

    def recommend_top_10(self, user_description: str, user_id: int | None = None, conn: sqlite3.Connection | None = None) -> pd.DataFrame:
        if self.xgb_model is None:
            raise RuntimeError("Call `train_and_evaluate()` before calling `recommend_top_10()`.")

        candidates = self.retrieve_bm25_candidates(user_description, top_n=60)
        if candidates["bm25_score"].max() <= 0.0:
            return pd.DataFrame(columns=["rank", "book_id", "title", "authors", "genres", "average_rating", "bm25_score", "xgb_relevance_score"])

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
            "average_rating", "bm25_score", "xgb_relevance_score"
        ]]
