import requests
import io
import zipfile
import pandas as pd

# Test downloading one year directly
year = 2024
url = f"https://www.cftc.gov/files/dea/history/fut_disagg_xls_{year}.zip"
print(f"Testing URL: {url}")

resp = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
print(f"Status: {resp.status_code}")
print(f"Content-Type: {resp.headers.get('Content-Type')}")
print(f"Size: {len(resp.content):,} bytes")

with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
    print(f"Files in zip: {zf.namelist()}")
    fname = zf.namelist()[0]
    print(f"Reading: {fname}")
    with zf.open(fname) as f:
        data = f.read()
        print(f"File size: {len(data):,} bytes")
        # Try reading
        if fname.lower().endswith(".xls"):
            df = pd.read_excel(io.BytesIO(data), engine="xlrd")
        elif fname.lower().endswith(".xlsx"):
            df = pd.read_excel(io.BytesIO(data), engine="openpyxl")
        else:
            df = pd.read_csv(io.BytesIO(data))

        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns[:10])}")

        # Filter gold
        for col in df.columns:
            if "market" in col.lower() and "exchange" in col.lower():
                gold_rows = df[df[col].str.upper().str.contains("GOLD", na=False)]
                print(f"\nGold rows ({len(gold_rows)}):")
                print(gold_rows[col].unique())
                break
