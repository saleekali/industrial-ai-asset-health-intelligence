
import json
from pathlib import Path

from src.data.load_nasa import load_fd001


# Load NASA FD001 test data
_, test_df, _ = load_fd001()

# Select engine 1
engine_id = 1

engine = test_df[
    test_df["unit_number"] == engine_id
].sort_values("cycle")

if len(engine) < 30:
    raise ValueError("Engine has fewer than 30 cycles.")

records = []

for _, row in engine.iterrows():

    record = {
        "cycle": int(row["cycle"]),
        "setting_1": float(row["setting_1"]),
        "setting_2": float(row["setting_2"]),
        "setting_3": float(row["setting_3"]),
    }

    for i in range(1, 22):
        column = f"sensor_{i}"
        record[column] = float(row[column])

    records.append(record)

request = {
    "engine_id": engine_id,
    "model": "lstm",
    "cycles": records,
}

output_path = (
    Path(__file__).resolve().parent
    / "nasa_api_request.json"
)

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(request, file, indent=2)

print("\nNASA API REQUEST GENERATED")
print("=" * 40)
print(f"Engine ID: {engine_id}")
print(f"Number of cycles: {len(records)}")
print(f"Last cycle: {records[-1]['cycle']}")
print(f"Output: {output_path}")
