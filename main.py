"""
Gold ML Trading System — Main entry point.

Usage examples:

  # Step 1: Download all data (first run ~2-4 hours for 15 years of ticks)
  python main.py --phase data --start 2010-01-01

  # Step 2: Build feature matrix
  python main.py --phase features --start 2010-01-01

  # Step 3: Train models
  python main.py --phase train

  # Step 4: Launch monitoring dashboard
  python main.py --dashboard

  # Run full pipeline
  python main.py --all --start 2010-01-01

  # Quick test with 3 months of data
  python main.py --all --start 2024-01-01 --end 2024-03-31
"""

import sys
import argparse
from pathlib import Path

# Ensure src is on the path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import main as pipeline_main, setup_logging, console


def run_dashboard():
    from src.monitoring.dashboard import create_app
    app = create_app()
    console.print("[cyan]Dashboard running at http://localhost:8050[/cyan]")
    app.run(debug=False, host="127.0.0.1", port=8050)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gold ML Trading System")
    parser.add_argument("--dashboard", action="store_true", help="Launch monitoring dashboard")
    args, remaining = parser.parse_known_args()

    if args.dashboard:
        setup_logging()
        run_dashboard()
    else:
        # Pass remaining args to pipeline
        sys.argv = [sys.argv[0]] + remaining
        pipeline_main()
