# VHR-YieldNet result payload (v3)

Status: the direction was approved by Rehan on 15 Dec 2026. v3 adds login, the
model raster convention and the advisory keys, and matches the current code.
The contract test is processing/test_result_payload.py. Written by Devesh.

## 1. Access

Every plot endpoint needs login. The browser sends the header
`Authorization: Token <key>`.

| Endpoint | Method | What it does |
|---|---|---|
| `/api/auth/token/` | POST | Body `username`, `password`. Returns `{"token": "..."}`. 400 for wrong credentials |
| `/api/auth/me/` | GET | Returns `id`, `username`, `display_name` of the logged-in user |
| `/api/auth/logout/` | POST | Deletes the token on the server. Returns 204 |
| `/api/v1/cadastral/health/` | GET | Open, no login. Returns `{"status": "ok"}` |
| `/api/v1/cadastral/plots/` | GET, POST | GET lists only my plots. POST saves a plot and the owner is the logged-in user (an owner in the body is ignored) |
| `/api/v1/cadastral/plots/<id>/` | GET, DELETE | My plots only |
| `/api/v1/cadastral/plots/<id>/result/` | GET | The result payload below |
| `/api/v1/cadastral/plots/<id>/heatmap/` | GET | Transparent PNG, see section 4 |

- A token has no expiry. There is one token per user, so logout also logs out
  that user's other devices.
- A browser `<img>` tag cannot send a header, so the frontend downloads the
  heatmap PNG with `fetch` and the token, and gives the map a local link.

| Case | Status | Body |
|---|---|---|
| Not logged in, or token no longer valid | 401 | `{"detail": "..."}` |
| Plot id does not exist, or belongs to someone else | 404 | `{"detail": "Not found."}` |
| Invalid polygon on save | 400 | field errors |
| Model raster has an unsupported `YIELD_UNIT` tag | 500 | server error (the file must be fixed) |

## 2. Result payload

`GET /api/v1/cadastral/plots/<id>/result/`

```json
{
  "plot_id": 1,
  "is_mock": true,
  "mock_parts": ["yield_grid", "stress_breakdown", "season", "observation_date", "confidence_interval", "shap_drivers"],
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
  },
  "advisory_keys": ["heat_main_cause", "salinity_secondary_cause"],
  "season": null,
  "observation_date": null,
  "confidence_interval": null,
  "shap_drivers": null
}
```

| Field | Type | Rule |
|---|---|---|
| `plot_id` | int | id of one of my plots |
| `is_mock` | bool | true while any part is still mock (the stress split is mock today) |
| `mock_parts` | list of str | the parts that are still mock, see section 3 |
| `unit` | str | `kg_per_pixel` (confirmed by Pratik) or `kg_per_m2` |
| `area_hectares`, `yield_tons`, `mean_yield_tons_per_hectare` | number | >= 0 |
| `stress_breakdown` | object | `heat_percent + salinity_percent` = 100 |
| `zones` | list | the field pixels split into yield thirds, ordered high, medium, low; `[]` when fewer than 3 pixels. The area-weighted mean of the zones equals `mean_yield_tons_per_hectare` |
| `heatmap.bounds` | list | `[[south, west], [north, east]]` |
| `heatmap.crs` | str | always `EPSG:4326`; the backend computes in EPSG:32643 and converts |
| `advisory_keys` | list of str | keys only, see section 5 |
| `season` | str or null | for example `2025-2026` |
| `observation_date` | str or null | ISO `YYYY-MM-DD` |
| `confidence_interval` | object or null | `lower_tons_per_hectare <= upper_tons_per_hectare` |
| `shap_drivers` | list or null | items have `feature` (str) and `impact` (number) |

The four model fields stay `null` until the real model delivers them. They are
never filled with invented numbers.

## 3. Where the yield comes from

The backend looks for `<MODEL_OUTPUT_DIR>/<plot_code>.tif`. `MODEL_OUTPUT_DIR`
is an environment variable in `.env` and is never committed. The file is used
only when it exists and fully covers the field. Otherwise the synthetic test
grid is used.

| Raster property | Value |
|---|---|
| Format | single-band Float32 GeoTIFF |
| CRS | EPSG:32643 |
| Pixel size | 2.5 m |
| NoData | -9999 |
| Unit | kg per pixel (tag `YIELD_UNIT`, default `kg_per_pixel`) |
| Test sample | tag `IS_MOCK=true` |

- `plot_code` must be a plain name (letters, digits, `_`, `-`, `.`). Anything
  else is never looked up as a file.
- A field that sticks out of the raster is not counted from that file, because
  it would give a yield that looks real but is too low.
- `mock_parts` contains `yield_grid` when the yield comes from the synthetic
  grid, or from a raster tagged `IS_MOCK=true`. A real raster removes it.

## 4. Heatmap

`GET /api/v1/cadastral/plots/<id>/heatmap/` returns `image/png`, transparent
outside the field. Pixels inside the field are coloured by yield third (low,
medium, high), the same split as `zones`. With a model raster the picture is
cut to the field plus 20 pixels around it. The frontend draws it with
`L.imageOverlay(url, bounds)`.

## 5. Advisory keys

The API sends keys only. The English and Hindi sentences are in
`frontend/src/advisory.js`. They describe what the model shows and make no
claim about the cause of a loss, and they contain no farming advice yet.

| Key | Meaning |
|---|---|
| `heat_main_cause` | heat shows the bigger effect |
| `heat_secondary_cause` | heat also shows some effect |
| `salinity_main_cause` | salty soil shows the bigger effect |
| `salinity_secondary_cause` | salty soil also shows some effect |

## 6. Open points

1. Does Pratik's export write one raster per plot named `<plot_code>.tif`, or
   one big tile per area?
2. Is the final kg per pixel dry weight or converted to standard moisture? The
   dashboard label depends on it.
3. `stress_breakdown` is mock until real SHAP output exists.