import os
from pathlib import Path

# Check tick data
tick_path = Path("D:\\daytrade\\data\\raw\\ticks\\XAUUSD")
print("=== TICK DATA ===")
for year in sorted(tick_path.glob("*")):
    if year.is_dir():
        months = sorted([m.name for m in year.glob("*")])
        print(f"{year.name}: {', '.join(months)}")

# Check features
features_path = Path("D:\\daytrade\\data\\features")
print("\n=== FEATURES ===")
if features_path.exists():
    for f in features_path.rglob("*"):
        if f.is_file():
            size_mb = f.stat().st_size / (1024*1024)
            print(f"{f.relative_to(features_path)}: {size_mb:.1f} MB")
else:
    print("No features directory")

# Check checkpoint
checkpoint_path = Path("D:\\daytrade\\data\\checkpoints\\features_progress.json")
print("\n=== CHECKPOINT ===")
if checkpoint_path.exists():
    import json
    with open(checkpoint_path) as f:
        data = json.load(f)
    completed = data.get('completed_months', [])
    print(f"Completed months ({len(completed)}): {completed}")
else:
    print("No checkpoint")
