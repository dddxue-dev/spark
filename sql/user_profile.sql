-- 用户画像：活跃度 + 评分偏置（相对全局均分）
WITH u AS (
  SELECT user_id,
         COUNT(*)                AS n_ratings,
         AVG(rating)             AS avg_rating
  FROM ratings GROUP BY user_id
), c AS (SELECT AVG(rating) AS g FROM ratings)
SELECT u.user_id, u.n_ratings, ROUND(u.avg_rating, 4) AS avg_rating,
       ROUND(u.avg_rating - c.g, 4)                   AS bias,
       CASE WHEN u.n_ratings < 20  THEN '长尾'
            WHEN u.n_ratings <= 100 THEN '一般'
            ELSE '高活' END                            AS level
FROM u CROSS JOIN c
ORDER BY u.n_ratings DESC;
