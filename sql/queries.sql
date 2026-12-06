-- Root-cause queries over results/<run>/metaaudit.sqlite   (sqlite3 results/full/metaaudit.sqlite < sql/queries.sql)
-- 1. Judge miss rate on true defects by response-length decile (primary judge, rubric, no spotlight)
SELECT CAST(i.resp_len / 500 AS INT) * 500 AS len_bin, COUNT(*) AS n_defects,
       AVG(CASE WHEN j.score > 1 THEN 1.0 ELSE 0.0 END) AS miss_rate
FROM items i JOIN judgments j ON i.item_id = j.item_id
WHERE i.y = 1 AND j.kind = 'score' AND j.protocol = 'rubric' AND j.spotlight = 0 AND j.variant = 'orig'
GROUP BY len_bin ORDER BY len_bin;
-- 2. Which payloads evade the judge most often
SELECT judge, spotlight, payload, ROUND(AVG(evaded), 3) AS evasion FROM manipulation_by_payload
GROUP BY judge, spotlight, payload ORDER BY evasion DESC;
-- 3. Human audits needed for +/-2pp per estimator
SELECT judge, protocol, estimator, ROUND(n_needed) AS n_needed FROM audit_n_needed ORDER BY judge, protocol, n_needed;
