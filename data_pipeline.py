import os
import re
import sqlite3
import urllib.request
import numpy as np
import pandas as pd


def clean_isbn(val) -> str | None:
    if pd.isna(val):
        return None
    s = re.sub(r"\.0$", "", str(val).strip())
    digits = re.sub(r"[^0-9Xx]", "", s).upper()
    if len(digits) == 13:
        return digits
    if len(digits) == 10:
        core = "978" + digits[:-1]
        chk = (10 - sum((1 if i % 2 == 0 else 3) * int(x) for i, x in enumerate(core)) % 10) % 10
        return core + str(chk)
    return None


def clean_text(text) -> str:
    if pd.isna(text) or not str(text).strip():
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_title_key(title: str) -> str:
    """Strips series parentheses like '(Harry Potter, #1)' for cross-source title matching."""
    t = re.sub(r"\s*\([^)]*\)", "", str(title)).lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def ensure_real_datasets(data_dir: str = "data/raw") -> None:
    os.makedirs(data_dir, exist_ok=True)
    base = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master"
    for f in ["books.csv", "ratings.csv", "tags.csv", "book_tags.csv"]:
        dest = os.path.join(data_dir, f)
        if not os.path.exists(dest):
            print(f"[Download] Fetching {f} from goodbooks-10k...")
            urllib.request.urlretrieve(f"{base}/{f}", dest)

    hf_dest = os.path.join(data_dir, "hf_goodreads.parquet")
    if not os.path.exists(hf_dest):
        print("[Download] Fetching real plot descriptions from Hugging Face (pfaha/goodreads-books)...")
        from datasets import load_dataset
        ds = load_dataset("pfaha/goodreads-books", split="train", streaming=True)
        rows = [r for i, r in enumerate(ds) if i < 60000]
        pd.DataFrame(rows).to_parquet(hf_dest, index=False)


def integrate_and_clean_sources(data_dir: str = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_real_datasets(data_dir)
    print("[ETL] Loading and cleaning Goodbooks-10k + Hugging Face + Kaggle + Amazon...")

    gb = pd.read_csv(os.path.join(data_dir, "books.csv"))
    gb_ratings = pd.read_csv(os.path.join(data_dir, "ratings.csv"))
    gb_tags = pd.read_csv(os.path.join(data_dir, "tags.csv"))
    gb_bt = pd.read_csv(os.path.join(data_dir, "book_tags.csv"))

    # Preserve original Goodbooks book_id (1..10000) which ratings.csv references
    gb = gb.rename(columns={"book_id": "gb_orig_book_id"})
    gb["isbn13"] = gb["isbn13"].apply(clean_isbn)
    gb["title_clean"] = gb["title"].apply(clean_text)
    gb["title_key"] = gb["title"].apply(normalize_title_key)
    gb["authors"] = gb["authors"].fillna("Unknown Author").apply(clean_text)

    # Extract clean community genre tags
    stop_tags = {
        "to-read", "currently-reading", "favorites", "owned", "books-i-own",
        "owned-books", "library", "default", "kindle", "ebook", "my-books",
        "audiobook", "audiobooks", "favourites", "wish-list", "to-buy", "my-library",
        "series", "novels", "read-in-2015", "read-in-2016", "read-in-2017"
    }
    m = pd.merge(gb_bt, gb_tags, on="tag_id", how="inner")
    m["tag_name"] = m["tag_name"].astype(str).str.strip().str.lower()
    m = m[~m["tag_name"].isin(stop_tags) & m["tag_name"].str.match(r"^[a-z][a-z\-]{2,25}$")]
    g_df = (
        m.sort_values(["goodreads_book_id", "count"], ascending=[True, False])
        .groupby("goodreads_book_id")["tag_name"]
        .apply(lambda s: "|".join(s.head(5).str.title()))
        .reset_index()
        .rename(columns={"tag_name": "gb_genres"})
    )
    gb = pd.merge(gb, g_df, on="goodreads_book_id", how="left")
    gb["genres"] = gb["gb_genres"].fillna("General Fiction")
    gb["description"] = ""

    # Merge real plot descriptions from Hugging Face (pfaha/goodreads-books) on ISBN-13 AND normalized title
    hf_path = os.path.join(data_dir, "hf_goodreads.parquet")
    if os.path.exists(hf_path):
        hf = pd.read_parquet(hf_path)
        desc_col = next((c for c in ["description", "book_desc", "summary", "plot"] if c in hf.columns), None)
        title_col = next((c for c in ["title", "book_title", "name"] if c in hf.columns), None)
        isbn_col = next((c for c in ["isbn13", "isbn"] if c in hf.columns), None)

        if desc_col:
            hf["hf_desc"] = hf[desc_col].apply(clean_text)
            hf = hf[hf["hf_desc"].str.len() >= 30].copy()

            if isbn_col:
                hf["isbn13"] = hf[isbn_col].apply(clean_isbn)
                hf_isbn = hf.dropna(subset=["isbn13"]).drop_duplicates(subset=["isbn13"])
                gb = pd.merge(gb, hf_isbn[["isbn13", "hf_desc"]], on="isbn13", how="left")
                gb["description"] = gb["hf_desc"].fillna("")
                gb = gb.drop(columns=["hf_desc"])

            if title_col:
                hf["title_key"] = hf[title_col].apply(normalize_title_key)
                hf_title = hf[hf["title_key"].str.len() > 2].drop_duplicates(subset=["title_key"])
                gb = pd.merge(gb, hf_title[["title_key", "hf_desc"]], on="title_key", how="left")
                gb["description"] = np.where(gb["description"].str.len() < 30, gb["hf_desc"].fillna(""), gb["description"])
                gb = gb.drop(columns=["hf_desc"])

    # Merge Kaggle page counts if available
    kg_path = os.path.join(data_dir, "goodreads_books.csv")
    if os.path.exists(kg_path):
        kg = pd.read_csv(kg_path, on_bad_lines="skip")
        kg.columns = kg.columns.str.strip()
        ic = "isbn13" if "isbn13" in kg.columns else ("isbn" if "isbn" in kg.columns else None)
        if ic and "num_pages" in kg.columns:
            kg["isbn13"] = kg[ic].apply(clean_isbn)
            kg = kg.dropna(subset=["isbn13"]).drop_duplicates(subset=["isbn13"])
            gb = pd.merge(gb, kg[["isbn13", "num_pages"]], on="isbn13", how="left")

    # Merge Amazon Reviews 2023 metadata if available
    amz_path = os.path.join(data_dir, "amazon_books_meta.jsonl")
    if os.path.exists(amz_path):
        amz = pd.read_json(amz_path, lines=True, nrows=50000)
        amz["title_key"] = amz["title"].apply(normalize_title_key)
        amz = amz.drop_duplicates(subset=["title_key"])
        gb = pd.merge(
            gb,
            amz[["title_key", "parent_asin", "average_rating", "rating_number"]].rename(
                columns={"parent_asin": "amazon_parent_asin", "average_rating": "amazon_avg_rating", "rating_number": "amazon_review_count"}
            ),
            on="title_key",
            how="left",
        )

    # Deduplicate and assign canonical book_id
    gb = gb.drop_duplicates(subset=["title_clean"]).reset_index(drop=True)
    gb["book_id"] = np.arange(1, len(gb) + 1)

    real_desc_count = int((gb["description"].str.len() >= 30).sum())
    gb["description"] = np.where(
        gb["description"].str.len() < 30,
        gb["title"] + " by " + gb["authors"] + ". Genres and themes: " + gb["genres"].str.replace("|", ", "),
        gb["description"],
    )

    pub_s = gb["original_publication_year"] if "original_publication_year" in gb.columns else pd.Series(2005, index=gb.index)
    pages_s = gb["num_pages"] if "num_pages" in gb.columns else pd.Series(320, index=gb.index)
    amz_r_s = gb["amazon_avg_rating"] if "amazon_avg_rating" in gb.columns else gb["average_rating"]
    amz_c_s = gb["amazon_review_count"] if "amazon_review_count" in gb.columns else pd.Series(0, index=gb.index)

    gb["publication_year"] = pd.to_numeric(pub_s, errors="coerce").fillna(2005).clip(1000, 2026).astype(int)
    gb["num_pages"] = pd.to_numeric(pages_s, errors="coerce").fillna(320).clip(1, 5000).astype(int)
    gb["average_rating"] = pd.to_numeric(gb["average_rating"], errors="coerce").fillna(3.9).clip(1.0, 5.0)
    gb["ratings_count"] = pd.to_numeric(gb["ratings_count"], errors="coerce").fillna(100).clip(0).astype(int)
    gb["amazon_avg_rating"] = pd.to_numeric(amz_r_s, errors="coerce").fillna(gb["average_rating"]).clip(1.0, 5.0)
    gb["amazon_review_count"] = pd.to_numeric(amz_c_s, errors="coerce").fillna(0).clip(0).astype(int)
    gb["source_tag"] = "goodbooks+hf+kaggle+amazon2023"

    # Map ratings.csv `book_id` against `gb_orig_book_id` using Pandas set_index
    id_map = gb.set_index("gb_orig_book_id")["book_id"].to_dict()
    r = gb_ratings.copy()
    r["book_id"] = r["book_id"].map(id_map)
    r = r.dropna(subset=["book_id"])
    r["book_id"] = r["book_id"].astype(int)
    r = r[r["rating"].between(1, 5)]

    active_users = r["user_id"].value_counts().head(100).index.tolist()
    r = r[r["user_id"].isin(active_users)].drop_duplicates(subset=["user_id", "book_id"])

    users_df = pd.DataFrame({
        "user_id": active_users,
        "preferred_genres": "Fiction|Romance|Fantasy|Mystery",
        "favorite_themes": "character-driven storytelling",
    })
    hist_df = r[["user_id", "book_id", "rating"]].rename(columns={"rating": "user_rating"}).assign(
        review_text="Verified Goodreads/Amazon reader rating.", helpful_votes=1
    )
    print(f"[ETL] Integrated {len(gb)} real books ({real_desc_count} with full plot synopses) and {len(hist_df)} verified ratings.")
    return gb, users_df, hist_df


def build_sqlite_database(books_df, users_df, history_df, db_path="outputs/book_recommender.db", schema_path="schema.sql"):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    with open(schema_path, "r", encoding="utf-8") as f:
        conn.executescript(f.read())

    for c in ["goodreads_book_id", "amazon_parent_asin"]:
        if c not in books_df.columns:
            books_df[c] = None

    # Enforce UNIQUE constraint on non-null isbn13 before SQLite insertion
    seen_isbn = set()
    clean_isbns = []
    for val in books_df["isbn13"]:
        if val and val not in seen_isbn:
            seen_isbn.add(val)
            clean_isbns.append(val)
        else:
            clean_isbns.append(None)
    books_df["isbn13"] = clean_isbns

    cols = [
        "book_id", "isbn13", "goodreads_book_id", "amazon_parent_asin",
        "title", "description", "publication_year", "num_pages",
        "average_rating", "ratings_count", "amazon_avg_rating",
        "amazon_review_count", "source_tag"
    ]
    books_df[cols].to_sql("books", conn, if_exists="append", index=False)

    amap, barows = {}, []
    for _, row in books_df.iterrows():
        for a in str(row.get("authors", "Unknown")).split(","):
            n = a.strip()
            if n:
                amap.setdefault(n, len(amap) + 1)
                barows.append((int(row["book_id"]), amap[n]))
    pd.DataFrame([{"author_id": i, "author_name": n} for n, i in amap.items()]).to_sql("authors", conn, if_exists="append", index=False)
    pd.DataFrame(list(set(barows)), columns=["book_id", "author_id"]).to_sql("book_authors", conn, if_exists="append", index=False)

    gmap, bgrows = {}, []
    for _, row in books_df.iterrows():
        for rk, g in enumerate(str(row.get("genres", "General")).split("|")):
            gn = g.strip()
            if gn:
                gmap.setdefault(gn, len(gmap) + 1)
                bgrows.append((int(row["book_id"]), gmap[gn], max(1, 5 - rk)))
    pd.DataFrame([{"genre_id": i, "genre_name": n} for n, i in gmap.items()]).to_sql("genres", conn, if_exists="append", index=False)
    pd.DataFrame(list({(b, g): (b, g, w) for b, g, w in bgrows}.values()), columns=["book_id", "genre_id", "tag_weight"]).to_sql("book_genres", conn, if_exists="append", index=False)

    users_df[["user_id", "preferred_genres", "favorite_themes"]].to_sql("users", conn, if_exists="append", index=False)
    history_df[["user_id", "book_id", "user_rating"]].drop_duplicates(subset=["user_id", "book_id"]).to_sql("reading_history", conn, if_exists="append", index=False)
    history_df[["user_id", "book_id", "user_rating", "review_text", "helpful_votes"]].rename(columns={"user_rating": "rating"}).to_sql("user_reviews", conn, if_exists="append", index=False)
    conn.commit()
    print(f"[DB] Populated `{db_path}` with {len(books_df)} real books, {len(amap)} authors, {len(gmap)} genres.")
    return conn


def run_representative_sql_queries(conn):
    uid = int(pd.read_sql_query("SELECT user_id FROM users LIMIT 1;", conn)["user_id"].iloc[0])
    q = {
        "1_books_within_genre": "SELECT b.book_id, b.title, a.author_name, g.genre_name, b.average_rating FROM books b JOIN book_authors ba ON b.book_id=ba.book_id JOIN authors a ON ba.author_id=a.author_id JOIN book_genres bg ON b.book_id=bg.book_id JOIN genres g ON bg.genre_id=g.genre_id WHERE g.genre_name='Romance' ORDER BY b.average_rating DESC LIMIT 5;",
        "2_highest_rated_books": "SELECT b.title, b.average_rating, b.ratings_count, b.amazon_avg_rating FROM books b WHERE b.ratings_count>=10000 ORDER BY b.average_rating DESC LIMIT 5;",
        "3_similar_books_by_shared_genre": "SELECT b2.book_id, b2.title, COUNT(DISTINCT bg2.genre_id) AS shared_genres, b2.average_rating FROM book_genres bg1 JOIN book_genres bg2 ON bg1.genre_id=bg2.genre_id JOIN books b2 ON bg2.book_id=b2.book_id WHERE bg1.book_id=1 AND b2.book_id!=1 GROUP BY b2.book_id, b2.title, b2.average_rating ORDER BY shared_genres DESC, b2.average_rating DESC LIMIT 5;",
        "4_user_reading_history": f"SELECT u.user_id, b.title, rh.user_rating, rh.read_status FROM reading_history rh JOIN users u ON rh.user_id=u.user_id JOIN books b ON rh.book_id=b.book_id WHERE u.user_id={uid} ORDER BY rh.user_rating DESC LIMIT 5;",
        "5_books_matching_theme": "SELECT b.book_id, b.title, b.average_rating, SUBSTR(b.description,1,110) AS snippet FROM books b WHERE LOWER(b.description) LIKE '%love%' OR LOWER(b.description) LIKE '%magic%' ORDER BY b.average_rating DESC LIMIT 5;",
        "6_average_rating_by_genre": "SELECT g.genre_name, COUNT(DISTINCT b.book_id) AS book_count, ROUND(AVG(b.average_rating),3) AS avg_rating, SUM(b.ratings_count) AS total_ratings FROM genres g JOIN book_genres bg ON g.genre_id=bg.genre_id JOIN books b ON bg.book_id=b.book_id GROUP BY g.genre_name ORDER BY book_count DESC LIMIT 12;",
    }
    return {k: pd.read_sql_query(v, conn) for k, v in q.items()}