CREATE TABLE learners (
    learner_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    preferred_script TEXT NOT NULL DEFAULT 'English',
    created_utc TEXT NOT NULL
);

CREATE TABLE lessons (
    lesson_id INTEGER PRIMARY KEY,
    topic_code TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    difficulty INTEGER NOT NULL CHECK (difficulty BETWEEN 1 AND 5)
);

CREATE TABLE enrollments (
    enrollment_id INTEGER PRIMARY KEY,
    learner_id INTEGER NOT NULL REFERENCES learners(learner_id) ON DELETE CASCADE,
    lesson_id INTEGER NOT NULL REFERENCES lessons(lesson_id) ON DELETE CASCADE,
    score REAL NOT NULL DEFAULT 0.0,
    completed_flag INTEGER NOT NULL DEFAULT 0,
    UNIQUE (learner_id, lesson_id)
);

CREATE INDEX idx_enrollments_learner_score ON enrollments(learner_id, score DESC);

INSERT INTO learners (learner_id, full_name, preferred_script, created_utc)
VALUES (101, 'Ananya Raman', 'Tamil', '2026-12-01T08:30:00Z'),
       (102, 'Karthik Subramanian', 'Tanglish', '2026-12-02T09:15:00Z');

SELECT l.full_name,
       COUNT(e.enrollment_id) AS completed_lessons,
       ROUND(AVG(e.score), 2) AS avg_score
FROM learners AS l
LEFT JOIN enrollments AS e
    ON l.learner_id = e.learner_id AND e.completed_flag = 1
GROUP BY l.learner_id, l.full_name
HAVING COUNT(e.enrollment_id) >= 1
ORDER BY avg_score DESC, l.full_name ASC;

WITH top_topics AS (
    SELECT lesson_id, AVG(score) AS mean_score
    FROM enrollments
    GROUP BY lesson_id
)
SELECT ls.topic_code, ls.title, ROUND(tt.mean_score, 2) AS mean_score
FROM lessons AS ls
JOIN top_topics AS tt ON tt.lesson_id = ls.lesson_id
WHERE ls.difficulty >= 2
ORDER BY tt.mean_score DESC;

UPDATE enrollments
SET completed_flag = 1
WHERE score >= 85.0 AND completed_flag = 0;

DELETE FROM enrollments
WHERE completed_flag = 0 AND score < 5.0;
