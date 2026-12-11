PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS user_reviews;
DROP TABLE IF EXISTS reading_history;
DROP TABLE IF EXISTS book_genres;
DROP TABLE IF EXISTS genres;
DROP TABLE IF EXISTS book_authors;
DROP TABLE IF EXISTS authors;
DROP TABLE IF EXISTS users;
DROP TABLE IF EXISTS books;

-- Core entity: Integrated catalog across Goodbooks-10k, Kaggle, Hugging Face, and Amazon 2023
CREATE TABLE books (
    book_id INTEGER PRIMARY KEY AUTOINCREMENT,
    isbn13 TEXT UNIQUE,
    goodreads_book_id INTEGER,
    amazon_parent_asin TEXT,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    publication_year INTEGER CHECK (publication_year IS NULL OR (publication_year >= 1000 AND publication_year <= 2026)),
    num_pages INTEGER CHECK (num_pages IS NULL OR num_pages > 0),
    average_rating REAL NOT NULL CHECK (average_rating >= 0.0 AND average_rating <= 5.0),
    ratings_count INTEGER NOT NULL DEFAULT 0 CHECK (ratings_count >= 0),
    amazon_avg_rating REAL CHECK (amazon_avg_rating IS NULL OR (amazon_avg_rating >= 0.0 AND amazon_avg_rating <= 5.0)),
    amazon_review_count INTEGER NOT NULL DEFAULT 0 CHECK (amazon_review_count >= 0),
    source_tag TEXT NOT NULL
);

-- Normalized Authors (Many-to-Many with Books)
CREATE TABLE authors (
    author_id INTEGER PRIMARY KEY AUTOINCREMENT,
    author_name TEXT NOT NULL UNIQUE
);

CREATE TABLE book_authors (
    book_id INTEGER NOT NULL,
    author_id INTEGER NOT NULL,
    PRIMARY KEY (book_id, author_id),
    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE,
    FOREIGN KEY (author_id) REFERENCES authors(author_id) ON DELETE CASCADE
);

-- Normalized Genres / Tags (Many-to-Many with Books)
CREATE TABLE genres (
    genre_id INTEGER PRIMARY KEY AUTOINCREMENT,
    genre_name TEXT NOT NULL UNIQUE
);

CREATE TABLE book_genres (
    book_id INTEGER NOT NULL,
    genre_id INTEGER NOT NULL,
    tag_weight INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (book_id, genre_id),
    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE,
    FOREIGN KEY (genre_id) REFERENCES genres(genre_id) ON DELETE CASCADE
);

-- Readers & Preferences
CREATE TABLE users (
    user_id INTEGER PRIMARY KEY,
    preferred_genres TEXT,
    favorite_themes TEXT
);

-- Reading History (Books previously read & rated by users)
CREATE TABLE reading_history (
    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    book_id INTEGER NOT NULL,
    user_rating REAL NOT NULL CHECK (user_rating >= 1.0 AND user_rating <= 5.0),
    read_status TEXT NOT NULL DEFAULT 'read',
    UNIQUE (user_id, book_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
);

-- Written Reviews (Enriched from Amazon Reviews 2023 & Goodreads)
CREATE TABLE user_reviews (
    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    book_id INTEGER NOT NULL,
    rating REAL NOT NULL CHECK (rating >= 1.0 AND rating <= 5.0),
    review_text TEXT NOT NULL,
    helpful_votes INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
);

-- Indexes to optimize JOINs and filtering (CS 210 Lecture 10/28 & 11/02)
CREATE INDEX idx_books_rating ON books(average_rating DESC);
CREATE INDEX idx_books_isbn ON books(isbn13);
CREATE INDEX idx_book_genres_genre ON book_genres(genre_id);
CREATE INDEX idx_reading_history_user ON reading_history(user_id);
CREATE INDEX idx_user_reviews_book ON user_reviews(book_id);