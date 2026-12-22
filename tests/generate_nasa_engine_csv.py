
from pathlib import Path

from src.data.load_nasa import load_fd001

# Load the original NASA FD001 training data
train_df, _, _ = load_fd001()

# Select Engine 1 and sort its cycles
engine_data = (
    train_df[train_df["unit_number"] == 1]
    .sort_values("cycle")
    .copy()
)

# Keep only the columns required by the dashboard
columns = (
    ["cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

output_path = Path("data/processed/demo_engine_1_cycles.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

engine_data[columns].to_csv(output_path, index=False)

print("CSV generated successfully!")
print(f"File: {output_path}")
print(f"Engine: 1")
print(f"Number of cycles: {len(engine_data)}")
print(engine_data[columns].head())
