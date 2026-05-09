from src.data.dukascopy import DukascopyDownloader
from src.features.microstructure import build_microstructure_features
import pandas as pd

d = DukascopyDownloader(symbol="XAUUSD", output_dir="data/raw/ticks", max_workers=2)
ticks = d.load_range("2024-11-04", "2024-11-04")
print(f"Loaded {len(ticks)} ticks")

features = build_microstructure_features(
    ticks,
    ofi_windows=[1, 5, 15, 30, 60, 120],
    rvol_windows=[30, 120, 300, 900],
)

print(f"\nFeature matrix: {features.shape[0]} rows x {features.shape[1]} columns")
print(f"\nFeature columns:")
for c in features.columns:
    non_null = features[c].notna().mean() * 100
    print(f"  {c:<30} non-null: {non_null:.1f}%  mean: {features[c].mean():.4f}")
