
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "nasa_cmapps"
    / "test_FD001.txt"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dashboard_samples"
)

OUTPUT_FILE = OUTPUT_DIR / "engine_1_fd001.csv"


COLUMNS = [
    "unit_number",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
    *[f"sensor_{i}" for i in range(1, 22)],
]


def main():

    print("Loading NASA FD001 test dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=COLUMNS,
    )

    engine_data = df[
        df["unit_number"] == 1
    ].copy()

    if engine_data.empty:
        raise ValueError(
            "Engine 1 was not found in the dataset."
        )

    engine_data = engine_data.drop(
        columns=["unit_number"]
    )

    engine_data = engine_data.sort_values(
        "cycle"
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    engine_data.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nCSV created successfully!")
    print(f"Output: {OUTPUT_FILE}")
    print("Engine: 1")
    print(f"Cycles: {len(engine_data)}")
    print(f"Columns: {len(engine_data.columns)}")

    print("\nFirst five records:")
    print(engine_data.head())

    print("\nLast five records:")
    print(engine_data.tail())


if __name__ == "__main__":
    main()
