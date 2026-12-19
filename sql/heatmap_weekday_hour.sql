-- 星期 × 小时 活跃热力图
SELECT dayofweek(ts) AS weekday, hour(ts) AS hour, COUNT(*) AS n_ratings
FROM ratings
GROUP BY dayofweek(ts), hour(ts)
ORDER BY weekday, hour;
