import sys
sys.path.insert(0, ".")
from src.data.cot_data import COTDataFetcher

print("Downloading CFTC COT data for COMEX gold (2010-2026)...")
cot = COTDataFetcher(output_dir="data/raw/cot")
df = cot.fetch_all_years(start_year=2010)
print(f"COT records downloaded: {len(df)}")

idx = cot.compute_cot_index()
latest = idx.iloc[-1]
print(f"\nLatest COT report: {latest.get('date', 'N/A')}")
print(f"  Commercial net:        {latest.get('comm_net', 'N/A')}")
print(f"  Commercial COT Index:  {latest.get('comm_cot_index', 'N/A'):.1f}" if latest.get('comm_cot_index') is not None else "  Commercial COT Index:  N/A")
print(f"  Money Manager net:     {latest.get('mm_net', 'N/A')}")
print(f"  MM COT Index:          {latest.get('mm_cot_index', 'N/A'):.1f}" if latest.get('mm_cot_index') is not None else "  MM COT Index:  N/A")
print(f"  Bullish signal:        {bool(latest.get('cot_bullish_signal', 0))}")
print(f"  Bearish signal:        {bool(latest.get('cot_bearish_signal', 0))}")
