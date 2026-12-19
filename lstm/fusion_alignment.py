
"""
Diagnostic satellite-WOFOST temporal alignment.

Preserves existing dataset partitions and separates
physical input observations from future targets.

This is not a validated yield training dataset.
"""

import csv
import math
from collections import defaultdict
from datetime import date
from pathlib import Path


PHYSICAL_COLUMNS = (
    'LAI',
    'TAGP',
    'TWLV',
    'TWST',
    'TWSO',
)


def read_rows(path):

    with Path(path).open(
        encoding='utf-8-sig',
        newline=''
    ) as f:

        return list(csv.DictReader(f))


def align_sequences(
    metadata_file,
    satellite_file,
    physical_file,
    *,
    field_id,
    season,
):

    # 1. Load accepted satellite observations.
    groups = defaultdict(dict)

    for row in read_rows(satellite_file):

        quality = row['quality_pass'].strip().lower()

        if quality not in ('true', 'false'):
            raise ValueError('Invalid quality flag')

        if (
            quality != 'true'
            or float(row['valid_coverage']) < 0.8
        ):
            continue

        key = (
            row['field_id'],
            row['season'],
        )

        day = date.fromisoformat(row['date'])

        ndvi = float(row['ndvi_mean'])

        if (
            day in groups[key]
            or not -1 <= ndvi <= 1
        ):
            raise ValueError(
                'Duplicate or invalid satellite observation'
            )

        groups[key][day] = ndvi

    # 2. Load physical simulation observations.
    physical = {}

    for row in read_rows(physical_file):

        day = date.fromisoformat(row['day'])

        values = tuple(
            float(row[c])
            for c in PHYSICAL_COLUMNS
        )

        if (
            day in physical
            or not all(map(math.isfinite, values))
        ):
            raise ValueError(
                'Duplicate or invalid physical observation'
            )

        physical[day] = values

    # 3. Reconstruct existing satellite sequences.
    records = []

    season_splits = {}

    seen = set()

    for row in read_rows(metadata_file):

        key = (
            row['field_id'],
            row['season'],
        )

        split = row['split']

        if split not in (
            'train',
            'validation',
            'test',
        ):
            raise ValueError('Invalid partition')

        if season_splits.setdefault(
            key[1], split
        ) != split:
            raise ValueError(
                'Season leakage detected'
            )

        start, end, target = [
            date.fromisoformat(row[c])
            for c in (
                'start_date',
                'end_date',
                'target_date',
            )
        ]

        identity = (
            key,
            start,
            end,
            target,
        )

        if identity in seen:
            raise ValueError('Duplicate sequence')

        seen.add(identity)

        obs = groups[key]

        dates = sorted(
            d for d in obs
            if start <= d <= end
        )

        later = sorted(
            d for d in obs
            if d > end
        )

        if (
            len(dates) != 4
            or dates[0] != start
            or dates[-1] != end
            or not later
            or later[0] != target
            or (target - end).days != 7
        ):
            raise ValueError(
                f'Sequence reconstruction failed: {identity}'
            )

        # Verify metadata against original observations.
        for day, column in (
            (end, 'last_ndvi'),
            (target, 'target_ndvi'),
        ):

            if not math.isclose(
                obs[day],
                float(row[column]),
                abs_tol=1e-8,
            ):
                raise ValueError(
                    f'NDVI metadata mismatch: {identity}'
                )

        # 4. Restrict physical observations to the
        # explicitly associated field and season.
        # This association is diagnostic, not biological
        # verification of the simulated crop.

        applicable = (
            physical
            if key == (field_id, season)
            else {}
        )

        inputs = tuple(
            applicable.get(d)
            for d in dates
        )

        mask = tuple(
            v is not None
            for v in inputs
        )

        # Future physical targets remain separate
        # from model input observations.

        records.append({
            'split': split,
            'field_id': key[0],
            'season': key[1],

            'input_dates': tuple(
                d.isoformat()
                for d in dates
            ),

            'physical_inputs': inputs,

            'physical_mask': mask,

            'target_date': target.isoformat(),

            'physical_target': applicable.get(target),

            'fully_matched': (
                all(mask)
                and target in applicable
            ),
        })

    return records


def main():

    root = Path(__file__).resolve().parent.parent

    records = align_sequences(
        root / 'lstm/growth_sequences_metadata.csv',

        root / 's2_field_vegetation_indices_timeseries.csv',

        root / 'wofost/outputs/production_water_limited_daily.csv',

        field_id='farmA',

        season='2025-2026',
    )

    print(
        'Reconstructed sequences:',
        len(records),
    )

    for split in (
        'train',
        'validation',
        'test',
    ):

        rows = [
            r for r in records
            if r['split'] == split
        ]

        print(
            split,

            'Total:',
            len(rows),

            'All input dates matched:',
            sum(
                all(r['physical_mask'])
                for r in rows
            ),

            'Target matched:',
            sum(
                r['physical_target'] is not None
                for r in rows
            ),

            'Fully matched:',
            sum(
                r['fully_matched']
                for r in rows
            ),
        )

    print(
        'Diagnostic alignment only. '
        'No training dataset exported.'
    )


if __name__ == '__main__':
    main()
