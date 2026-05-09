from src.data.dukascopy import DukascopyDownloader
import pandas as pd

downloader = DukascopyDownloader(symbol='XAUUSD', output_dir='data/raw/ticks')
ticks = downloader.load_range(start='2025-11-02', end='2026-04-30')
print(f'Loaded ticks: {len(ticks)} rows')
print(f'Columns: {list(ticks.columns)}')
print(f'Index name: {ticks.index.name}')
if 'timestamp' in ticks.columns:
    print(f'Timestamp range: {ticks["timestamp"].min()} to {ticks["timestamp"].max()}')
print('\nFirst 5 rows:')
print(ticks.head())
print('\nData types:')
print(ticks.dtypes)
