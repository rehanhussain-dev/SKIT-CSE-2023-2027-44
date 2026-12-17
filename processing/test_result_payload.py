import copy
import re
import unittest

from shapely.geometry import box, mapping

from make_synthetic_grid import DEFAULT_POLYGON
from result_payload import MODEL_FIELDS, build_result

EXPECTED_KEYS = {
    "plot_id",
    "is_mock",
    "mock_parts",
    "unit",
    "area_hectares",
    "yield_tons",
    "mean_yield_tons_per_hectare",
    "stress_breakdown",
    "zones",
    "heatmap",
    "advisory_keys",
    "season",
    "observation_date",
    "confidence_interval",
    "shap_drivers",
}


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def contract_problems(payload):
    """Return a list of broken rules. An empty list means the payload is valid."""
    missing = EXPECTED_KEYS - set(payload)
    extra = set(payload) - EXPECTED_KEYS
    if missing or extra:
        return [f"missing keys {sorted(missing)}, unexpected keys {sorted(extra)}"]

    problems = []

    if not isinstance(payload["plot_id"], int):
        problems.append("plot_id must be an int")
    if not isinstance(payload["is_mock"], bool):
        problems.append("is_mock must be a bool")
    if payload["unit"] not in ("kg_per_pixel", "kg_per_m2"):
        problems.append("unit must be kg_per_pixel or kg_per_m2")

    for name in ("area_hectares", "yield_tons", "mean_yield_tons_per_hectare"):
        if not is_number(payload[name]) or payload[name] < 0:
            problems.append(f"{name} must be a number >= 0")

    stress = payload["stress_breakdown"]
    if abs(stress["heat_percent"] + stress["salinity_percent"] - 100) > 0.2:
        problems.append("heat_percent + salinity_percent must be 100")

    zones = payload["zones"]
    labels = [zone["label"] for zone in zones]
    if labels not in ([], ["high", "medium", "low"]):
        problems.append("zones must be [] or high, medium, low in that order")
    if zones:
        total_area = sum(zone["area_hectares"] for zone in zones)
        weighted = (
            sum(z["yield_tons_per_hectare"] * z["area_hectares"] for z in zones)
            / total_area
        )
        if abs(weighted - payload["mean_yield_tons_per_hectare"]) > 0.01:
            problems.append("zones do not match mean_yield_tons_per_hectare")
        if abs(total_area - payload["area_hectares"]) > 0.001:
            problems.append("zone areas do not add up to area_hectares")

    heatmap = payload["heatmap"]
    (south, west), (north, east) = heatmap["bounds"]
    if not (south < north and west < east):
        problems.append("heatmap.bounds must be [[south, west], [north, east]]")
    if heatmap["crs"] != "EPSG:4326":
        problems.append("heatmap.crs must be EPSG:4326")
    if not isinstance(heatmap["image_url"], str):
        problems.append("heatmap.image_url must be a string")
    if set(heatmap["legend"]) != {"low", "medium", "high"}:
        problems.append("heatmap.legend must have low, medium and high")

    advisory = payload["advisory_keys"]
    if not (isinstance(advisory, list) and all(isinstance(k, str) for k in advisory)):
        problems.append("advisory_keys must be a list of strings")

    for name in MODEL_FIELDS:
        if payload[name] is None and name not in payload["mock_parts"]:
            problems.append(f"{name} is null but not listed in mock_parts")

    season = payload["season"]
    if season is not None and not isinstance(season, str):
        problems.append("season must be a string or null")

    observed = payload["observation_date"]
    if observed is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(observed)):
        problems.append("observation_date must be YYYY-MM-DD or null")

    interval = payload["confidence_interval"]
    if interval is not None:
        low = interval.get("lower_tons_per_hectare")
        high = interval.get("upper_tons_per_hectare")
        if not (is_number(low) and is_number(high) and low <= high):
            problems.append("confidence_interval needs lower <= upper")

    drivers = payload["shap_drivers"]
    if drivers is not None:
        for item in drivers:
            if not (isinstance(item.get("feature"), str) and is_number(item.get("impact"))):
                problems.append("shap_drivers items need feature (str) and impact (number)")
                break

    return problems


def sample_payload(polygon=DEFAULT_POLYGON):
    return build_result(1, polygon, "http://testserver/heatmap/")


class ResultContractTests(unittest.TestCase):
    def test_default_polygon_matches_contract(self):
        self.assertEqual(contract_problems(sample_payload()), [])

    def test_tiny_polygon_matches_contract(self):
        # Fewer than three pixels: zones become [] but the shape must stay valid
        tiny = mapping(box(75.844, 28.126, 75.844002, 28.126002))
        payload = sample_payload(tiny)
        self.assertEqual(payload["zones"], [])
        self.assertEqual(contract_problems(payload), [])

    def test_filled_model_fields_match_contract(self):
        # What the payload will look like once the real model delivers
        payload = copy.deepcopy(sample_payload())
        payload["season"] = "2025-2026"
        payload["observation_date"] = "2026-03-15"
        payload["confidence_interval"] = {
            "lower_tons_per_hectare": 3.6,
            "upper_tons_per_hectare": 4.4,
        }
        payload["shap_drivers"] = [{"feature": "peak_ndvi", "impact": 0.42}]
        payload["mock_parts"] = ["yield_grid", "stress_breakdown"]
        self.assertEqual(contract_problems(payload), [])

    def test_missing_key_is_caught(self):
        payload = sample_payload()
        del payload["heatmap"]
        self.assertTrue(contract_problems(payload))

    def test_extra_key_is_caught(self):
        payload = sample_payload()
        payload["yieldTons"] = 1
        self.assertTrue(contract_problems(payload))

    def test_broken_stress_split_is_caught(self):
        payload = copy.deepcopy(sample_payload())
        payload["stress_breakdown"]["heat_percent"] = 10
        self.assertTrue(contract_problems(payload))

    def test_bad_confidence_interval_is_caught(self):
        payload = copy.deepcopy(sample_payload())
        payload["confidence_interval"] = {
            "lower_tons_per_hectare": 5.0,
            "upper_tons_per_hectare": 4.0,
        }
        self.assertTrue(contract_problems(payload))


if __name__ == "__main__":
    unittest.main()