import os
import urllib.request
import pandas as pd
from datasets import load_dataset

os.makedirs("data/raw", exist_ok=True)

# 1. Download Goodbooks-10k CSVs directly from the official GitHub repository
gb_base = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master"
for fname in ["books.csv", "ratings.csv", "tags.csv", "book_tags.csv"]:
    dest = os.path.join("data/raw", fname)
    if not os.path.exists(dest):
        print(f"Downloading {fname} from Goodbooks-10k...")
        urllib.request.urlretrieve(f"{gb_base}/{fname}", dest)

# 2. Download real book descriptions & genres from Hugging Face (pfaha/goodreads-books)
hf_dest = os.path.join("data/raw", "hf_goodreads.parquet")
if not os.path.exists(hf_dest):
    print("Downloading real descriptions & genres from Hugging Face (pfaha/goodreads-books)...")
    ds = load_dataset("pfaha/goodreads-books", split="train", streaming=True)
    rows = []
    for i, row in enumerate(ds):
        if i >= 15000:  # Pulls 15,000 real Goodreads books with descriptions & genres
            break
        rows.append(row)
    pd.DataFrame(rows).to_parquet(hf_dest, index=False)

print("Real datasets saved in data/raw/! Now run: python main.py")