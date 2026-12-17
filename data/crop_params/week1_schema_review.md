# User Story 4 — Week 1: API Schema Audit & Data Staging

**Dates:** 14/12/2026 – 20/12/2026  
**Reviewed Branch:** `origin/devesh/polygon-tool` (`docs/payload-schema.md` v2, `processing/result_payload.py`)

## API Schema Review Notes
- Verified `GET /api/v1/cadastral/plots/<id>/result/` fields: `plot_id`, `is_mock`, `mock_parts`, `unit`, `area_hectares`, `yield_tons`, `mean_yield_tons_per_hectare`, `stress_breakdown`, `zones`, `heatmap`, `advisory_keys`, and nullable `MODEL_FIELDS` (`season`, `observation_date`, `confidence_interval`, `shap_drivers`).
- **Action 1 (`unit` scope):** Clarify in `docs/payload-schema.md` that `unit` (`kg_per_pixel` / `kg_per_m2`) applies to the underlying raster/grid layer, not the summary tons/ha yield fields.
- **Action 2 (`advisory_keys`):** Document deterministic tie-breaker (`heat_percent >= salinity_percent`) and that `heat_percent + salinity_percent = 100`.
- **Action 3 (`Access` section):** Update Section 4 to reflect that `FarmPlot` has no `owner` column yet and the nullable `owner` ForeignKey migration is approved.

## Crop Parameter Staging
- Created `data/crop_params/raw/` and `data/crop_params/processed/` for ICAR-DRMR / GCES 2026 records (no raw files staged locally yet).
