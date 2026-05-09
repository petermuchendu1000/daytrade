from src.data.dukascopy import DukascopyDownloader

d = DukascopyDownloader(symbol="XAUUSD", output_dir="data/raw/ticks", max_workers=2)

count = d.download_range(start="2024-11-04", end="2024-11-04")
print(f"Ticks downloaded: {count}")

ticks = d.load_range("2024-11-04", "2024-11-04")
print(f"Loaded {len(ticks)} ticks")

if not ticks.empty:
    print(ticks.head(3).to_string())
    print(f"Price range: {ticks['mid'].min():.2f} - {ticks['mid'].max():.2f}")
    print(f"Spread range: {ticks['spread'].min():.3f} - {ticks['spread'].max():.3f}")
    print(f"Timestamp range: {ticks['timestamp'].min()} to {ticks['timestamp'].max()}")
