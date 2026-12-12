CREATE TABLE authors (
    author_id INTEGER PRIMARY KEY,
    display_name TEXT NOT NULL,
    country_code TEXT NOT NULL
);

CREATE TABLE publications (
    pub_id INTEGER PRIMARY KEY,
    isbn TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    published_year INTEGER NOT NULL,
    language_code TEXT NOT NULL,
    author_id INTEGER NOT NULL REFERENCES authors(author_id)
);

CREATE TABLE circulation (
    loan_id INTEGER PRIMARY KEY,
    pub_id INTEGER NOT NULL REFERENCES publications(pub_id),
    borrower_card TEXT NOT NULL,
    issued_date TEXT NOT NULL,
    returned_date TEXT
);

INSERT INTO authors (author_id, display_name, country_code)
VALUES (1, 'Meenakshi Sundaram', 'IN'),
       (2, 'Daniel Alvarez', 'US'),
       (3, 'Priya Natarajan', 'IN');

INSERT INTO publications (pub_id, isbn, title, published_year, language_code, author_id)
VALUES (10, '978-0-00-000010-1', 'Fundamentals of Algorithms', 2024, 'en', 2),
       (11, '978-0-00-000011-8', 'Tamil Phonology Handbook', 2025, 'ta', 1);

SELECT p.title,
       a.display_name AS author_name,
       COUNT(c.loan_id) AS total_loans,
       SUM(CASE WHEN c.returned_date IS NULL THEN 1 ELSE 0 END) AS active_loans
FROM publications AS p
JOIN authors AS a ON a.author_id = p.author_id
LEFT JOIN circulation AS c ON c.pub_id = p.pub_id
GROUP BY p.pub_id, p.title, a.display_name
ORDER BY total_loans DESC, p.title ASC;

SELECT p.language_code, COUNT(*) AS book_count, MIN(p.published_year) AS earliest_year
FROM publications AS p
GROUP BY p.language_code
HAVING COUNT(*) >= 1;

UPDATE circulation
SET returned_date = '2026-12-10'
WHERE loan_id = 500 AND returned_date IS NULL;
