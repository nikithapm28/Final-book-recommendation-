# Book Recommender (CS 210)

A backend book recommendation pipeline that combines four book and review datasets into a 3NF SQLite database and ranks unread book matches from natural-language prompts. It uses BM25 keyword retrieval for candidate generation followed by an XGBoost reranker trained on text similarity, genre overlap, and rating signals.

## Pipeline

Raw Datasets (Goodbooks-10k, Hugging Face, Kaggle, Amazon 2023)
        │
        ▼
  data_pipeline.py   ──► Cleans ISBNs/text, normalizes schema, builds SQLite DB
        │
        ▼
recommender_models.py ──► BM25 Top-50 retrieval ──► XGBoost Top-10 reranking
        │
        ▼
   visualize.py      ──► Exports 6 exploratory & evaluation PNG charts

## How to Run

1. Create and activate a virtual environment:
   python3 -m venv venv
   source venv/bin/activate

2. Install dependencies:
   pip install pandas numpy scikit-learn xgboost rank-bm25 matplotlib seaborn datasets pyarrow

3. Run the full pipeline and interactive CLI:
   python main.py

This builds `outputs/book_recommender.db`, runs the SQL queries, evaluates BM25 vs. XGBoost, saves the figures, and opens the interactive recommendation prompt (`q` to exit).

## How to Generate the Graphs

Running `python main.py` automatically generates all 6 charts. To regenerate only the charts from the existing database:

python -c '
import sqlite3
from recommender_models import HybridBookRecommender, load_catalog_from_db
from visualize import generate_all_six_graphs

conn = sqlite3.connect("outputs/book_recommender.db")
rec = HybridBookRecommender(load_catalog_from_db(conn), conn=conn, random_state=42)
eval_res = rec.train_and_evaluate()
generate_all_six_graphs(conn=conn, eval_results=eval_res, output_dir="outputs/figures")
conn.close()
'

All 6 charts are saved to `outputs/figures/`. Open them on macOS with:
open outputs/figures/*.png
