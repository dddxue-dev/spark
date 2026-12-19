-- 口碑榜：贝叶斯平均（m = 50，C = 3.5339）
SELECT m.movie_id,
       m.title,
       COUNT(*)                          AS votes,
       ROUND(AVG(r.rating), 4)           AS avg_rating,
       ROUND(COUNT(*) / (COUNT(*) + 50) * AVG(r.rating)
             + 50 / (COUNT(*) + 50) * 3.5339, 4) AS bayes_rating
FROM ratings r
JOIN movies m USING (movie_id)
GROUP BY m.movie_id, m.title
HAVING COUNT(*) >= 20
ORDER BY bayes_rating DESC, votes DESC
LIMIT 20;
