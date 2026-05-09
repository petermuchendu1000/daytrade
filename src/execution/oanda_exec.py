"""
OANDA v20 REST API execution engine for XAU/USD.

OANDA is one of the most reputable retail/institutional FX brokers:
- Regulated: CFTC, NFA (US), FCA (UK), ASIC (AU)
- Reliable REST + streaming API
- Competitive spreads on XAU/USD (~0.30-0.50 in normal conditions)
- Supports fractional lot sizes (0.01 oz minimum)
- Free demo account for testing

API docs: https://developer.oanda.com/rest-live-v20/introduction/
"""

import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional

import oandapyV20
import oandapyV20.endpoints.accounts as accounts
import oandapyV20.endpoints.instruments as instruments
import oandapyV20.endpoints.orders as orders
import oandapyV20.endpoints.positions as positions
import oandapyV20.endpoints.pricing as pricing
import oandapyV20.endpoints.trades as trades_ep
from oandapyV20.exceptions import V20Error
from dotenv import load_dotenv

from src.execution.risk import TradeOrder, RiskManager

load_dotenv()
logger = logging.getLogger(__name__)

OANDA_INSTRUMENT = "XAU_USD"


class OANDAExecutor:

    def __init__(
        self,
        api_key: Optional[str] = None,
        account_id: Optional[str] = None,
        environment: str = "practice",   # "practice" or "live"
    ):
        self.api_key = api_key or os.getenv("OANDA_API_KEY")
        self.account_id = account_id or os.getenv("OANDA_ACCOUNT_ID")
        self.environment = environment

        if not self.api_key or not self.account_id:
            raise ValueError(
                "OANDA credentials required. Set OANDA_API_KEY and OANDA_ACCOUNT_ID "
                "in your .env file. Get free practice account at oanda.com"
            )

        self.client = oandapyV20.API(
            access_token=self.api_key,
            environment=self.environment,
        )
        self._verify_connection()

    def _verify_connection(self):
        try:
            r = accounts.AccountDetails(self.account_id)
            resp = self.client.request(r)
            balance = float(resp["account"]["balance"])
            currency = resp["account"]["currency"]
            logger.info(f"OANDA connected | Account: {self.account_id} | Balance: {balance:.2f} {currency} | Mode: {self.environment}")
        except V20Error as e:
            raise ConnectionError(f"OANDA connection failed: {e}")

    def get_account_balance(self) -> float:
        r = accounts.AccountDetails(self.account_id)
        resp = self.client.request(r)
        return float(resp["account"]["balance"])

    def get_live_price(self) -> dict:
        """Get current bid/ask for XAU/USD."""
        r = pricing.PricingInfo(
            accountID=self.account_id,
            params={"instruments": OANDA_INSTRUMENT}
        )
        resp = self.client.request(r)
        price_data = resp["prices"][0]
        bid = float(price_data["bids"][0]["price"])
        ask = float(price_data["asks"][0]["price"])
        return {
            "bid": bid,
            "ask": ask,
            "mid": (bid + ask) / 2,
            "spread": ask - bid,
            "tradeable": price_data.get("tradeable", True),
            "timestamp": datetime.now(tz=timezone.utc),
        }

    def get_open_trades(self) -> list:
        r = trades_ep.OpenTrades(self.account_id)
        resp = self.client.request(r)
        return resp.get("trades", [])

    def get_open_positions(self) -> list:
        r = positions.OpenPositions(self.account_id)
        resp = self.client.request(r)
        return resp.get("positions", [])

    def submit_limit_order(
        self,
        order: TradeOrder,
        expire_seconds: int = 300,
    ) -> Optional[str]:
        """
        Submit a limit order with attached TP and SL.
        Returns trade/order ID if successful, None on failure.

        We always use LIMIT orders (never market) to:
        1. Control exact entry price
        2. Avoid paying the spread on entry
        3. Ensure entry at our signal price
        """
        if not order.approved:
            logger.warning(f"Order not approved: {order.reject_reason}")
            return None

        # OANDA units: positive = long, negative = short
        # For XAU_USD: 1 unit = 1 troy oz
        units = order.lot_size * 100  # lots × 100 oz/lot
        if order.direction == "short":
            units = -units

        # ISO timestamp for GTC/GTD expiry
        expiry = datetime.now(tz=timezone.utc)
        from datetime import timedelta
        expiry = expiry + timedelta(seconds=expire_seconds)
        expiry_str = expiry.strftime("%Y-%m-%dT%H:%M:%S.000000Z")

        order_body = {
            "order": {
                "type": "LIMIT",
                "instrument": OANDA_INSTRUMENT,
                "units": str(int(units)),
                "price": str(round(order.entry_price, 2)),
                "timeInForce": "GTD",
                "gtdTime": expiry_str,
                "takeProfitOnFill": {
                    "price": str(round(order.tp_price, 2)),
                    "timeInForce": "GTC",
                },
                "stopLossOnFill": {
                    "price": str(round(order.sl_price, 2)),
                    "timeInForce": "GTC",
                    "guaranteed": False,
                },
                "comment": f"Gold_ML_{order.direction}_{order.confidence:.3f}",
            }
        }

        try:
            r = orders.OrderCreate(self.account_id, data=order_body)
            resp = self.client.request(r)

            if "orderCreateTransaction" in resp:
                order_id = resp["orderCreateTransaction"]["id"]
                logger.info(
                    f"LIMIT ORDER PLACED | ID: {order_id} | "
                    f"{order.direction.upper()} {abs(int(units))} oz @ {order.entry_price:.2f} | "
                    f"TP: {order.tp_price:.2f} | SL: {order.sl_price:.2f} | "
                    f"Risk: ${order.risk_amount:.2f}"
                )
                return order_id
            else:
                logger.error(f"Unexpected order response: {resp}")
                return None

        except V20Error as e:
            logger.error(f"Order submission failed: {e}")
            return None

    def cancel_order(self, order_id: str) -> bool:
        try:
            r = orders.OrderCancel(self.account_id, orderID=order_id)
            self.client.request(r)
            logger.info(f"Order {order_id} cancelled")
            return True
        except V20Error as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False

    def close_trade(self, trade_id: str) -> Optional[float]:
        """Close an open trade. Returns realized P&L."""
        try:
            r = trades_ep.TradeClose(self.account_id, tradeID=trade_id)
            resp = self.client.request(r)
            pnl = float(resp.get("orderFillTransaction", {}).get("pl", 0))
            logger.info(f"Trade {trade_id} closed | P&L: ${pnl:.2f}")
            return pnl
        except V20Error as e:
            logger.error(f"Failed to close trade {trade_id}: {e}")
            return None

    def get_candles(
        self,
        granularity: str = "S5",  # 5-second candles
        count: int = 500,
    ) -> list:
        """
        Get recent OHLCV candles for live feature computation.
        Granularity options: S5, S10, S15, S30, M1, M2, M4, M5, M10, M15, M30, H1
        """
        r = instruments.InstrumentsCandles(
            OANDA_INSTRUMENT,
            params={
                "granularity": granularity,
                "count": count,
                "price": "MBA",  # Mid, Bid, Ask
            }
        )
        resp = self.client.request(r)
        return resp.get("candles", [])

    def stream_prices(self, callback, heartbeat_interval: int = 5):
        """
        Stream live tick prices via OANDA streaming API.
        callback(price_dict) is called on each tick.
        Runs until interrupted.
        """
        import oandapyV20.endpoints.pricing as stream_pricing

        r = stream_pricing.PricingStream(
            self.account_id,
            params={"instruments": OANDA_INSTRUMENT}
        )

        logger.info(f"Starting price stream for {OANDA_INSTRUMENT}")
        try:
            for msg in self.client.request(r):
                if msg.get("type") == "PRICE":
                    bid = float(msg["bids"][0]["price"])
                    ask = float(msg["asks"][0]["price"])
                    tick = {
                        "timestamp": datetime.now(tz=timezone.utc),
                        "bid": bid,
                        "ask": ask,
                        "mid": (bid + ask) / 2,
                        "spread": ask - bid,
                        "bid_vol": float(msg["bids"][0].get("liquidity", 1)),
                        "ask_vol": float(msg["asks"][0].get("liquidity", 1)),
                    }
                    callback(tick)
                elif msg.get("type") == "HEARTBEAT":
                    logger.debug(f"Stream heartbeat: {msg.get('time')}")
        except Exception as e:
            logger.error(f"Price stream error: {e}")
            raise
