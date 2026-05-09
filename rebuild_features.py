import pandas as pd
from pathlib import Path
from rich.console import Console

console = Console()

monthly_dir = Path("data/features/monthly")
output_file = Path("data/features/microstructure_features.parquet")

# Get all monthly files
monthly_files = sorted(monthly_dir.glob("features_*.parquet"))
console.print(f"[cyan]Found {len(monthly_files)} monthly feature files[/cyan]")

if not monthly_files:
    console.print("[red]No monthly files found[/red]")
    exit(1)

print("Files to combine:")
for f in monthly_files:
    print(f"  {f.name}")

# Load and combine in batches to avoid memory overflow
batch_size = 5  # Combine 5 months at a time
combined = None
total_rows = 0

for batch_start in range(0, len(monthly_files), batch_size):
    batch_end = min(batch_start + batch_size, len(monthly_files))
    batch_files = monthly_files[batch_start:batch_end]
    
    batch_dfs = []
    batch_rows = 0
    for file_path in batch_files:
        df = pd.read_parquet(file_path)
        rows = len(df)
        batch_rows += rows
        total_rows += rows
        batch_dfs.append(df)
        console.print(f"[{batch_start + len(batch_dfs)}/{len(monthly_files)}] Loaded {file_path.name}: {rows:,} rows")
    
    # Combine this batch
    batch_combined = pd.concat(batch_dfs, ignore_index=True)
    batch_combined = batch_combined.sort_values("timestamp").reset_index(drop=True)
    
    # Merge with previous batches
    if combined is None:
        combined = batch_combined
    else:
        combined = pd.concat([combined, batch_combined], ignore_index=True)
        combined = combined.sort_values("timestamp").reset_index(drop=True)
    
    console.print(f"[cyan]Batch {batch_start//batch_size + 1} done: {batch_rows:,} rows (total: {total_rows:,})[/cyan]")

console.print(f"[cyan]Combined shape: {combined.shape}[/cyan]")
console.print(f"[cyan]Date range: {combined['timestamp'].min()} to {combined['timestamp'].max()}[/cyan]")

# Save
output_file.parent.mkdir(parents=True, exist_ok=True)
combined.to_parquet(output_file, compression="snappy", index=False)

console.print(f"[green]✓ Saved {output_file} with {len(combined):,} rows[/green]")
