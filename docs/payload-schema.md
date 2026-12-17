# VHR-YieldNet result payload (draft v2)

Status: Rehan approved the direction on 15 Dec 2026 (separate PNG heatmap,
login required, extra model fields). Written by Devesh.

## 1. Result endpoint

`GET /api/v1/cadastral/plots/<id>/result/`

### Working today

```json
{
  "plot_id": 1,
  "is_mock": true,
  "mock_parts": ["yield_grid", "stress_breakdown"],
  "unit": "kg_per_pixel",
  "area_hectares": 17.4044,
  "yield_tons": 69.704,
  "mean_yield_tons_per_hectare": 4.005,
  "stress_breakdown": { "heat_percent": 59.7, "salinity_percent": 40.3 },
  "zones": [
    { "zone_id": 1, "label": "high", "yield_tons_per_hectare": 4.71, "area_hectares": 5.8012 },
    { "zone_id": 2, "label": "medium", "yield_tons_per_hectare": 4.002, "area_hectares": 5.8012 },
    { "zone_id": 3, "label": "low", "yield_tons_per_hectare": 3.303, "area_hectares": 5.8019 }
  ],
  "heatmap": {
    "image_url": "http://127.0.0.1:8000/api/v1/cadastral/plots/1/heatmap/",
    "bounds": [[28.1235, 75.8414], [28.1284, 75.8465]],
    "crs": "EPSG:4326",
    "legend": { "low": "#d9534f", "medium": "#f0ad4e", "high": "#2e7d32" }
  }
}
```

### To be added (agreed with Rehan, model fields)

These come from the real SRGAN + LSTM-WOFOST pipeline. Until it exists they
are `null` (not invented numbers) and are listed in `mock_parts`.

```json
{
  "season": "2025-2026",
  "observation_date": "2026-03-15",
  "confidence_interval": {
    "lower_tons_per_hectare": 3.6,
    "upper_tons_per_hectare": 4.4
  },
  "shap_drivers": [
    { "feature": "peak_ndvi", "impact": 0.42 },
    { "feature": "heat_stress_days", "impact": -0.18 }
  ],
  "advisory_keys": ["heat_main_cause", "salinity_secondary_cause"]
}
```

The numbers above are examples of the format only.

## 2. Field rules

| Field | Type | Rule |
|---|---|---|
| `plot_id` | int | existing plot id |
| `is_mock` | bool | true until real model output is used |
| `mock_parts` | list of str | which parts are still mock |
| `unit` | str | `kg_per_pixel` or `kg_per_m2` (waiting for Pratik) |
| `area_hectares`, `yield_tons`, `mean_yield_tons_per_hectare` | number | >= 0 |
| `stress_breakdown` | object | `heat_percent + salinity_percent` = 100 |
| `zones` | list | high, medium, low in that order; `[]` if fewer than 3 pixels |
| `heatmap.crs` | str | always `EPSG:4326`; the backend computes in EPSG:32643 and converts |
| `heatmap.bounds` | list | `[[south, west], [north, east]]` |
| `season` | str or null | for example `2025-2026` |
| `observation_date` | str or null | ISO `YYYY-MM-DD` |
| `confidence_interval` | object or null | `lower_tons_per_hectare <= upper_tons_per_hectare` |
| `shap_drivers` | list or null | items have `feature` (str) and `impact` (number) |
| `advisory_keys` | list of str | text keys only; Hindi and English text lives in the frontend |

## 3. Heatmap

`GET /api/v1/cadastral/plots/<id>/heatmap/` returns a transparent PNG
(`image/png`). Leaflet draws it with `L.imageOverlay(image_url, bounds)`.

## 4. Access (decided with Rehan)

- The result endpoint requires login (token).
- A farmer sees only their own plots (owner filter).
- Whether `FarmPlot` has an `owner` column is still open. Adding it needs
  a migration on the shared database, so it needs Rehan's approval first.

## 5. Errors

| Case | Status | Body |
|---|---|---|
| Not logged in | 401 | `{"detail": "..."}` |
| Plot id does not exist (or not yours) | 404 | `{"detail": "Not found."}` |