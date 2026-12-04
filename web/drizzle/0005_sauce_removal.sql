INSERT INTO "modifiers" ("slug", "name", "price_delta_cents", "applies_to", "aliases") VALUES
('no-sauce', 'No Sauce', 0, '["burgers","chicken","salads"]'::jsonb, '["no sauce","without sauce"]'::jsonb)
ON CONFLICT ("slug") DO NOTHING;
