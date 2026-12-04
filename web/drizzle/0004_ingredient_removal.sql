INSERT INTO "modifiers" ("slug", "name", "price_delta_cents", "applies_to", "aliases") VALUES
('no-bacon', 'No Bacon', 0, '["burgers","chicken","salads"]'::jsonb, '["no bacon","without bacon"]'::jsonb),
('no-lettuce', 'No Lettuce', 0, '["burgers","chicken","salads"]'::jsonb, '["no lettuce","without lettuce"]'::jsonb),
('no-tomato', 'No Tomato', 0, '["burgers","chicken","salads"]'::jsonb, '["no tomato","without tomato"]'::jsonb)
ON CONFLICT ("slug") DO NOTHING;
