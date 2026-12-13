-- Episode series-group lookups filter on provider without a scope, which the
-- (scope_id, provider, provider_id) index cannot serve, so every lookup
-- scanned the whole alias table.
CREATE INDEX idx_movie_version_aliases_provider
ON movie_version_aliases (provider, scope_id, media_mapping_id);

-- The only group_id index on this table is partial (canonical = 1), so joins
-- that do not constrain canonical rebuilt a temporary index per query.
CREATE INDEX idx_movie_version_group_ids_group
ON movie_version_group_ids (group_id);
