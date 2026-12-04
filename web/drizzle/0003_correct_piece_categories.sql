-- Correct the bootstrap rule that matched "pie" inside "piece".
-- Keep item ids, price snapshots, and all customer orders intact.
UPDATE "menu_items"
SET "category" = CASE WHEN "name" ILIKE '%nugget%' THEN 'sides' ELSE 'chicken' END,
    "aliases" = ("aliases" - 'dessert' - 'sweet')
      || CASE WHEN "name" ILIKE '%nugget%' THEN '["side"]'::jsonb ELSE '["chicken"]'::jsonb END
      || CASE WHEN "name" ILIKE '%sweet%' THEN '["sweet"]'::jsonb ELSE '[]'::jsonb END
WHERE "category" = 'desserts'
  AND "name" ~* '(^|[[:space:]])pieces?([[:space:]]|$)'
  AND "name" ~* '(chicken|tenders)';
