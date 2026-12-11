import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def generate_all_six_graphs(
    conn: sqlite3.Connection,
    eval_results: dict,
    output_dir: str = "outputs/figures",
) -> list[str]:
    """Generates and saves all 6 required EDA & model evaluation figures."""
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_paths = []

    # Load SQL-backed tables for EDA graphs 1-3
    genre_df = pd.read_sql_query(
        """
        SELECT g.genre_name, COUNT(DISTINCT bg.book_id) AS book_count
        FROM genres g
        JOIN book_genres bg ON g.genre_id = bg.genre_id
        GROUP BY g.genre_name
        ORDER BY book_count DESC
        LIMIT 12;
        """,
        conn,
    )
    books_df = pd.read_sql_query(
        "SELECT title, average_rating, ratings_count, amazon_review_count FROM books;",
        conn,
    )

    # ---------------------------------------------------------
    # GRAPH 1: Genre Distribution (Bar Chart)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=genre_df, x="book_count", y="genre_name", palette="viridis", hue="genre_name", legend=False, ax=ax)
    ax.set_title("Graph 1: Genre Distribution Across Integrated Book Catalog", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Books")
    ax.set_ylabel("Genre")
    for container in ax.containers:
        ax.bar_label(container, padding=3, fontsize=9)
    plt.tight_layout()
    p1 = os.path.join(output_dir, "graph1_genre_distribution.png")
    plt.savefig(p1, dpi=200)
    plt.close(fig)
    saved_paths.append(p1)

    # ---------------------------------------------------------
    # GRAPH 2: Book Rating Distribution (Histogram)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(books_df["average_rating"], bins=25, kde=True, color="#2b5c8f", ax=ax)
    mean_r = books_df["average_rating"].mean()
    median_r = books_df["average_rating"].median()
    ax.axvline(mean_r, color="#d95f02", linestyle="--", linewidth=1.8, label=f"Mean: {mean_r:.2f}")
    ax.axvline(median_r, color="#1b9e77", linestyle="-.", linewidth=1.8, label=f"Median: {median_r:.2f}")
    ax.set_title("Graph 2: Distribution of Book Average Ratings", fontsize=13, fontweight="bold")
    ax.set_xlabel("Average Rating (1.0 – 5.0)")
    ax.set_ylabel("Number of Books")
    ax.legend()
    plt.tight_layout()
    p2 = os.path.join(output_dir, "graph2_rating_distribution.png")
    plt.savefig(p2, dpi=200)
    plt.close(fig)
    saved_paths.append(p2)

    # ---------------------------------------------------------
    # GRAPH 3: Ratings vs. Number of Reviews (Scatter Plot)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        books_df["ratings_count"],
        books_df["average_rating"],
        alpha=0.55,
        edgecolors="none",
        color="#3b7ea1",
    )
    ax.set_xscale("log")
    ax.set_title("Graph 3: Average Rating vs. Number of Reviews (Log Scale)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Ratings / Reviews (Log Scale)")
    ax.set_ylabel("Average Rating (1.0 – 5.0)")
    plt.tight_layout()
    p3 = os.path.join(output_dir, "graph3_ratings_vs_reviews.png")
    plt.savefig(p3, dpi=200)
    plt.close(fig)
    saved_paths.append(p3)

    # ---------------------------------------------------------
    # GRAPH 4: BM25 vs. XGBoost Evaluation Metrics (Grouped Bar Chart)
    # ---------------------------------------------------------
    metrics_names = ["Precision@10", "Recall@10", "NDCG@10", "MRR"]
    bm25_vals = [eval_results["bm25_test"][m] for m in metrics_names]
    xgb_vals = [eval_results["xgb_test"][m] for m in metrics_names]

    x = np.arange(len(metrics_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    rects1 = ax.bar(x - width / 2, bm25_vals, width, label="BM25 (Baseline)", color="#7f8c8d")
    rects2 = ax.bar(x + width / 2, xgb_vals, width, label="XGBoost (ML Reranker)", color="#1f77b4")

    ax.set_title("Graph 4: Model Comparison on Unseen Test Prompts (BM25 vs. XGBoost)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.set_ylim(0, 1.12)
    ax.legend()
    ax.bar_label(rects1, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(rects2, fmt="%.3f", padding=3, fontsize=9)
    plt.tight_layout()
    p4 = os.path.join(output_dir, "graph4_bm25_vs_xgboost.png")
    plt.savefig(p4, dpi=200)
    plt.close(fig)
    saved_paths.append(p4)

    # ---------------------------------------------------------
    # GRAPH 5: Recommendation Performance by Cutoff K (Line Graph)
    # ---------------------------------------------------------
    curve_df = eval_results["cutoff_curve"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(curve_df["K"], curve_df["BM25_NDCG"], marker="o", linestyle="--", color="#7f8c8d", label="BM25 NDCG@K")
    ax.plot(curve_df["K"], curve_df["XGBoost_NDCG"], marker="o", linewidth=2.2, color="#1f77b4", label="XGBoost NDCG@K")
    ax.plot(curve_df["K"], curve_df["BM25_Precision"], marker="s", linestyle="--", color="#e67e22", label="BM25 Precision@K")
    ax.plot(curve_df["K"], curve_df["XGBoost_Precision"], marker="s", linewidth=2.2, color="#2ca02c", label="XGBoost Precision@K")

    ax.set_title("Graph 5: Ranking Performance Across Cutoff K (K = 1, 3, 5, 10, 20)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Recommendation Cutoff (K)")
    ax.set_ylabel("Metric Score")
    ax.set_xticks(curve_df["K"])
    ax.set_ylim(0, 1.08)
    ax.legend()
    plt.tight_layout()
    p5 = os.path.join(output_dir, "graph5_performance_by_k.png")
    plt.savefig(p5, dpi=200)
    plt.close(fig)
    saved_paths.append(p5)

    # ---------------------------------------------------------
    # GRAPH 6: XGBoost Feature Importance (Horizontal Bar Chart)
    # ---------------------------------------------------------
    imp = eval_results["feature_importances"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(imp.index, imp.values, color="#2a9d8f")
    ax.set_title("Graph 6: XGBoost Feature Importance for Book Relevance Reranking", fontsize=13, fontweight="bold")
    ax.set_xlabel("Relative Gain Importance")
    ax.set_ylabel("Engineered Feature")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    plt.tight_layout()
    p6 = os.path.join(output_dir, "graph6_xgboost_feature_importance.png")
    plt.savefig(p6, dpi=200)
    plt.close(fig)
    saved_paths.append(p6)

    return saved_paths