import requests, io, zipfile, pandas as pd

resp = requests.get("https://www.cftc.gov/files/dea/history/fut_disagg_xls_2024.zip", timeout=120, headers={"User-Agent": "Mozilla/5.0"})
with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
    with zf.open(zf.namelist()[0]) as f:
        df = pd.read_excel(io.BytesIO(f.read()), engine="xlrd")

# Show all column names containing key terms
for col in df.columns:
    if any(k in col for k in ["Money", "NonRept", "Prod", "Open", "Date"]):
        print(col)
