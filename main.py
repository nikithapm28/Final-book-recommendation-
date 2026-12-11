import pandas as pd
from data_pipeline import (
    build_sqlite_database,
    integrate_and_clean_sources,
    run_representative_sql_queries,
)
from recommender_models import HybridBookRecommender, load_catalog_from_db
from visualize import generate_all_six_graphs


def main() -> None:
    print("=" * 72)
    print("CS 210 FINAL PROJECT: HYBRID BM25 + XGBOOST BOOK RECOMMENDER BACKEND")
    print("=" * 72)

    # 1. Data Preparation & Cleaning
    books_df, users_df, history_df = integrate_and_clean_sources(data_dir="data/raw")

    # 2. Normalized Relational Database Construction & Representative SQL Queries
    conn = build_sqlite_database(
        books_df=books_df,
        users_df=users_df,
        history_df=history_df,
        db_path="outputs/book_recommender.db",
        schema_path="schema.sql",
    )

    print("\n--- Step 2: Executing Representative SQL Queries ---")
    sql_results = run_representative_sql_queries(conn)
    for query_name, res_df in sql_results.items():
        print(f"\n[SQL Query: {query_name}]")
        print(res_df.to_string(index=False))

    # 3. Train & Evaluate BM25 Baseline vs. XGBoost Reranker (70 / 15 / 15 Split)
    print("\n--- Step 3: Training & Evaluating BM25 vs. XGBoost Reranker ---")
    catalog_df = load_catalog_from_db(conn)
    recommender = HybridBookRecommender(catalog_df, conn=conn, random_state=42)
    eval_results = recommender.train_and_evaluate()

    print("\nQuery-Grouped Split Sizes:", eval_results["split_sizes"])
    print("Test Set — BM25 Baseline:", eval_results["bm25_test"])
    print("Test Set — XGBoost Reranker:", eval_results["xgb_test"])
    print("\nPerformance Across Cutoff K:")
    print(eval_results["cutoff_curve"].to_string(index=False))

    # 4. Generate All 6 Required Exploratory & Evaluation Graphs
    print("\n--- Step 4: Generating Exploratory & Evaluation Visualizations ---")
    generate_all_six_graphs(conn=conn, eval_results=eval_results, output_dir="outputs/figures")

    # 5. Interactive User Prompt Recommendation Demo
    print("\n--- Step 5: Interactive Book Recommendation Demo ---")
    sample_uids = pd.read_sql_query("SELECT user_id FROM users LIMIT 5;", conn)["user_id"].tolist()
    print(f"Sample valid User IDs in DB: {sample_uids}")

    while True:
        raw_uid = input("\nEnter User ID (or press Enter for anonymous, 'q' to quit): ").strip()
        if raw_uid.lower() == "q":
            break
        user_id = int(raw_uid) if raw_uid.isdigit() else None

        user_prompt = input("Describe the vibe/type of book you want to read: ").strip()
        if user_prompt.lower() == "q":
            break
        if not user_prompt:
            continue

        top10_df = recommender.recommend_top_10(user_description=user_prompt, user_id=user_id, conn=conn)
        if top10_df.empty:
            print("\nNo matching books found for those keywords. Try describing a genre, setting, or theme.")
            continue

        print(f"\nTop 10 Unread Recommendations for User={user_id} | Prompt: '{user_prompt}'")
        print(top10_df.to_string(index=False))

    conn.close()
    print("\nSession ended. Database connection closed.")


if __name__ == "__main__":
    main()