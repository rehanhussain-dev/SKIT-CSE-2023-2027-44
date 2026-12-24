
import argparse
import csv
import math
from pathlib import Path
from collections import Counter
from datetime import date


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(
        description="Integrate shared seasonal partitions with field-level data"
    )

    parser.add_argument("--handoff-dir", type=Path, required=True)
    parser.add_argument("--field-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    # Load Rehan's shared dataset partitions
    metadata = {}
    season_splits = {}

    for split in ("train", "val", "test"):
        path = args.handoff_dir / f"lstm_{split}.csv"

        for row in read_csv(path):
            key = (row["season"], row["date"])

            if key in metadata:
                raise ValueError(f"Duplicate partition key: {key}")

            if row["split"] != split:
                raise ValueError(f"Incorrect partition: {key}")

            previous = season_splits.setdefault(row["season"], split)

            if previous != split:
                raise ValueError(
                    f"Season leakage detected: {row['season']}"
                )

            metadata[key] = row

    # Load our existing field-masked dataset
    field_rows = read_csv(args.field_csv)

    integrated = []
    rejected = 0
    seen = set()

    for row in field_rows:
        key = (row["season"], row["date"])

        if key in seen:
            raise ValueError(f"Duplicate field observation: {key}")

        seen.add(key)

        if row["quality_pass"].strip().lower() != "true":
            rejected += 1
            continue

        if key not in metadata:
            raise ValueError(
                f"Accepted observation has no partition: {key}"
            )

        coverage = float(row["valid_coverage"])

        if not math.isfinite(coverage) or not 0.8 <= coverage <= 1.0:
            raise ValueError(f"Invalid field coverage: {key}")

        for feature in ("ndvi_mean", "ndre_mean", "si_mean"):
            if not math.isfinite(float(row[feature])):
                raise ValueError(f"Invalid {feature}: {key}")

        meta = metadata[key]

        # Preserve our field-level vegetation measurements
        result = dict(row)

        result["split"] = meta["split"]

        # Calendar-based labels are not verified biological stages
        result["phenology_stage_provisional"] = meta["phenology_stage"]
        result["phenology_status"] = "calendar_proxy_unverified"

        integrated.append(result)

    if not integrated:
        raise ValueError("No eligible observations found")

    # Sort observations chronologically within each season
    integrated.sort(
        key=lambda r: (r["field_id"], r["season"], r["date"])
    )

    # Recalculate observation gaps after field-quality filtering
    previous_dates = {}

    for row in integrated:
        group = (row["field_id"], row["season"])
        current = date.fromisoformat(row["date"])

        previous = previous_dates.get(group)

        row["days_since_prev_accepted_obs"] = (
            (current - previous).days if previous else 0
        )

        previous_dates[group] = current

    # Write a separate dataset without overwriting existing files
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(integrated[0].keys())
        )

        writer.writeheader()
        writer.writerows(integrated)

    counts = Counter(row["split"] for row in integrated)

    print("\nINTEGRATION SUMMARY")
    print("-" * 45)
    print("Original field observations:", len(field_rows))
    print("Partition observations:", len(metadata))
    print("Rejected field observations:", rejected)
    print("Integrated observations:", len(integrated))
    print("Training observations:", counts["train"])
    print("Validation observations:", counts["val"])
    print("Testing observations:", counts["test"])
    print("Season leakage: NONE")
    print("Field vegetation measurements: PRESERVED")
    print("Phenology labels: PROVISIONAL")
    print("Output:", args.output)
    print("Integration completed successfully.")


if __name__ == "__main__":
    main()
