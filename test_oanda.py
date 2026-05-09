import sys
sys.path.insert(0, ".")
from dotenv import load_dotenv
load_dotenv("config/.env")

from src.execution.oanda_exec import OANDAExecutor

# Connect and verify
ex = OANDAExecutor(environment="practice")

# Live price
price = ex.get_live_price()
print(f"\nLive XAU/USD Price:")
print(f"  Bid:    ${price['bid']:.3f}")
print(f"  Ask:    ${price['ask']:.3f}")
print(f"  Mid:    ${price['mid']:.3f}")
print(f"  Spread: ${price['spread']:.3f}")
print(f"  Tradeable: {price['tradeable']}")

# Account balance
balance = ex.get_account_balance()
print(f"\nAccount Balance: ${balance:,.2f}")

# Open positions
positions = ex.get_open_positions()
print(f"Open Positions: {len(positions)}")

# Open trades
trades = ex.get_open_trades()
print(f"Open Trades:    {len(trades)}")

print("\nOANDA connection: FULLY OPERATIONAL")
