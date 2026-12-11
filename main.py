from data_pipeline import (
    integrate_and_clean_sources,
    build_sqlite_database,
    run_representative_sql_queries,
)
from recommender_models import load_catalog_from_db, HybridBookRecommender
from visualize import generate_all_six_graphs


def main():
    print("=" * 72)
    print("CS 210 FINAL PROJECT: HYBRID BM25 + XGBOOST BOOK RECOMMENDER BACKEND")
    print("=" * 72)

    # Step 1: Data Collection, Cleaning, & Multi-Source Integration
    books_df, users_df, history_df = integrate_and_clean_sources(data_dir="data/raw")

    # Step 2: Build Normalized SQLite Database & Execute Representative SQL Queries
    conn = build_sqlite_database(
        books_df,
        users_df,
        history_df,
        db_path="outputs/book_recommender.db",
        schema_path="schema.sql",
    )

    print("\n--- Step 2: Representative SQL Queries Output ---")
    sql_results = run_representative_sql_queries(conn)
    for q_name, df_res in sql_results.items():
        print(f"\n[Query: {q_name}]")
        print(df_res.to_string(index=False))

    # Step 3: Train & Evaluate BM25 (Baseline) vs. XGBoost (ML Reranker)
    print("\n--- Step 3: Training & Evaluating BM25 vs. XGBoost (70/15/15 Split) ---")
    catalog_df = load_catalog_from_db(conn)
    recommender = HybridBookRecommender(catalog_df, random_state=42)
    eval_results = recommender.train_and_evaluate()

    print(f"Split Summary: {eval_results['split_sizes']}")
    print(f"BM25 Baseline Test Metrics : {eval_results['bm25_test']}")
    print(f"XGBoost Reranker Metrics   : {eval_results['xgb_test']}")

    # Step 4: Generate All 6 Required Graphs
    print("\n--- Step 4: Generating 6 Pipeline Visualizations ---")
    saved_figs = generate_all_six_graphs(conn, eval_results, output_dir="outputs/figures")
    for path in saved_figs:
        print(f"  Saved -> {path}")

    # Step 5: Interactive User Prompt Mode
    print("\n" + "=" * 72)
    print("INTERACTIVE BOOK RECOMMENDER (Type 'quit' or 'exit' to stop)")
    print("=" * 72)

    while True:
        user_id_raw = input("\nEnter User ID (1-40, or press Enter for guest): ").strip()
        if user_id_raw.lower() in {"quit", "exit"}:
            break
        user_id = int(user_id_raw) if user_id_raw.isdigit() else None

        user_prompt = input("Describe the book vibe, plot, or genres you want: ").strip()
        if user_prompt.lower() in {"quit", "exit"}:
            break
        if not user_prompt:
            print("Please enter a description.")
            continue

        top10_df = recommender.recommend_top_10(user_prompt, user_id=user_id, conn=conn)
        print("\nTop 10 Recommended Books:")
        print(
            top10_df[["rank", "title", "authors", "genres", "average_rating", "bm25_score", "xgb_relevance_score"]]
            .to_string(index=False)
        )

    conn.close()
    print("\nSession ended. Database connection closed.")


if __name__ == "__main__":
    main()