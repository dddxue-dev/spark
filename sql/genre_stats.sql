-- 各类型评分与评价量（genres 已爆炸为一行一类型）
SELECT g.genre,
       COUNT(*)                        AS n_ratings,
       COUNT(DISTINCT r.movie_id)      AS n_movies,
       ROUND(AVG(r.rating), 4)         AS avg_rating
FROM movies_genres g
JOIN ratings r USING (movie_id)
GROUP BY g.genre
HAVING COUNT(*) >= 50
ORDER BY n_ratings DESC;
