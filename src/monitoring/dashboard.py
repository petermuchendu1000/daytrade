"""
Real-time performance monitoring dashboard.
Runs as a local web app on http://localhost:8050
Shows live P&L, trade history, regime status, and model confidence.
"""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc

logger = logging.getLogger(__name__)


def create_app(
    trade_log_path: str = "logs/trades.csv",
    refresh_interval_ms: int = 5000,
) -> dash.Dash:

    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY],
        title="Gold ML Trading — Live Monitor",
    )

    app.layout = dbc.Container([
        dbc.Row([
            dbc.Col([
                html.H2("XAU/USD ML Trading System", className="text-warning"),
                html.Small(id="last-update", className="text-muted"),
            ])
        ], className="mt-3 mb-2"),

        # KPI row
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardBody([html.H5("Daily P&L"), html.H3(id="daily-pnl", className="text-success")])
            ]), width=2),
            dbc.Col(dbc.Card([
                dbc.CardBody([html.H5("Win Rate"), html.H3(id="win-rate", className="text-info")])
            ]), width=2),
            dbc.Col(dbc.Card([
                dbc.CardBody([html.H5("Open Positions"), html.H3(id="open-pos")])
            ]), width=2),
            dbc.Col(dbc.Card([
                dbc.CardBody([html.H5("Macro Regime"), html.H3(id="regime-badge")])
            ]), width=2),
            dbc.Col(dbc.Card([
                dbc.CardBody([html.H5("Model Confidence"), html.H3(id="model-conf")])
            ]), width=2),
            dbc.Col(dbc.Card([
                dbc.CardBody([html.H5("System Status"), html.H3(id="system-status")])
            ]), width=2),
        ], className="mb-3"),

        # Charts row
        dbc.Row([
            dbc.Col(dcc.Graph(id="equity-curve"), width=8),
            dbc.Col(dcc.Graph(id="regime-gauge"), width=4),
        ], className="mb-3"),

        # Trade log table
        dbc.Row([
            dbc.Col([
                html.H5("Recent Trades"),
                html.Div(id="trade-table"),
            ])
        ]),

        dcc.Interval(id="refresh", interval=refresh_interval_ms, n_intervals=0),
    ], fluid=True)

    @app.callback(
        [
            Output("daily-pnl", "children"),
            Output("daily-pnl", "className"),
            Output("win-rate", "children"),
            Output("open-pos", "children"),
            Output("regime-badge", "children"),
            Output("regime-badge", "className"),
            Output("model-conf", "children"),
            Output("system-status", "children"),
            Output("system-status", "className"),
            Output("equity-curve", "figure"),
            Output("regime-gauge", "figure"),
            Output("trade-table", "children"),
            Output("last-update", "children"),
        ],
        Input("refresh", "n_intervals")
    )
    def update_dashboard(n):
        trades = _load_trades(trade_log_path)
        now = datetime.now(tz=timezone.utc)

        # Daily P&L
        today_trades = trades[trades["timestamp"].dt.date == now.date()] if not trades.empty else pd.DataFrame()
        daily_pnl = today_trades["pnl"].sum() if not today_trades.empty else 0.0
        pnl_str = f"${daily_pnl:+,.2f}"
        pnl_class = "text-success" if daily_pnl >= 0 else "text-danger"

        # Win rate
        if not today_trades.empty and "pnl" in today_trades.columns:
            wr = (today_trades["pnl"] > 0).mean() * 100
            wr_str = f"{wr:.0f}%"
        else:
            wr_str = "N/A"

        open_pos = "0"  # Would query OANDA in production

        # Regime (would read from live scorer in production)
        regime_score = _read_latest_regime_score()
        if regime_score is None:
            regime_str, regime_class = "N/A", "text-muted"
        elif regime_score > 30:
            regime_str, regime_class = f"LONG ({regime_score:.0f})", "text-success"
        elif regime_score < -30:
            regime_str, regime_class = f"SHORT ({regime_score:.0f})", "text-danger"
        else:
            regime_str, regime_class = f"NEUTRAL ({regime_score:.0f})", "text-warning"

        conf_str = "—"
        status_str = "ACTIVE"
        status_class = "text-success"

        # Equity curve
        equity_fig = _build_equity_curve(trades)

        # Regime gauge
        gauge_fig = _build_regime_gauge(regime_score or 0)

        # Trade table
        trade_table = _build_trade_table(trades.tail(20))

        last_update = f"Last update: {now.strftime('%H:%M:%S UTC')}"

        return (
            pnl_str, pnl_class, wr_str, open_pos,
            regime_str, regime_class, conf_str,
            status_str, status_class,
            equity_fig, gauge_fig, trade_table,
            last_update
        )

    return app


def _load_trades(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["timestamp", "direction", "entry", "exit", "pnl", "lots"])
    try:
        df = pd.read_csv(p)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df
    except Exception:
        return pd.DataFrame()


def _read_latest_regime_score() -> Optional[float]:
    path = Path("data/features/latest_regime.txt")
    if path.exists():
        try:
            return float(path.read_text().strip())
        except Exception:
            pass
    return None


def _build_equity_curve(trades: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    if not trades.empty and "pnl" in trades.columns:
        trades = trades.sort_values("timestamp")
        trades["cumulative_pnl"] = trades["pnl"].cumsum()
        fig.add_trace(go.Scatter(
            x=trades["timestamp"],
            y=trades["cumulative_pnl"],
            mode="lines",
            name="Cumulative P&L",
            line=dict(color="#00bc8c", width=2),
            fill="tozeroy",
            fillcolor="rgba(0, 188, 140, 0.1)",
        ))

    fig.update_layout(
        title="Cumulative P&L",
        paper_bgcolor="#303030",
        plot_bgcolor="#252525",
        font=dict(color="#ffffff"),
        xaxis=dict(gridcolor="#444"),
        yaxis=dict(gridcolor="#444", tickprefix="$"),
        margin=dict(l=40, r=20, t=40, b=40),
        height=350,
    )
    return fig


def _build_regime_gauge(score: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Macro Regime Score", "font": {"color": "#ffffff"}},
        delta={"reference": 0},
        gauge={
            "axis": {"range": [-100, 100], "tickwidth": 1, "tickcolor": "#888"},
            "bar": {"color": "#00bc8c" if score > 0 else "#e74c3c"},
            "bgcolor": "#303030",
            "borderwidth": 2,
            "bordercolor": "#555",
            "steps": [
                {"range": [-100, -30], "color": "rgba(231, 76, 60, 0.3)"},
                {"range": [-30, 30], "color": "rgba(255, 193, 7, 0.2)"},
                {"range": [30, 100], "color": "rgba(0, 188, 140, 0.3)"},
            ],
            "threshold": {
                "line": {"color": "#ffffff", "width": 4},
                "thickness": 0.75,
                "value": score,
            },
        },
        number={"font": {"color": "#ffffff"}},
    ))
    fig.update_layout(
        paper_bgcolor="#303030",
        font=dict(color="#ffffff"),
        margin=dict(l=20, r=20, t=60, b=20),
        height=350,
    )
    return fig


def _build_trade_table(trades: pd.DataFrame) -> html.Table:
    if trades.empty:
        return html.P("No trades yet.", className="text-muted")

    cols = [c for c in ["timestamp", "direction", "entry", "exit", "pnl", "lots"] if c in trades.columns]

    header = html.Thead(html.Tr([html.Th(c.title()) for c in cols]))
    rows = []
    for _, row in trades.iterrows():
        pnl_val = row.get("pnl", 0)
        style = {"color": "#00bc8c"} if pnl_val > 0 else {"color": "#e74c3c"} if pnl_val < 0 else {}
        cells = []
        for c in cols:
            val = row.get(c, "")
            if c == "timestamp":
                val = str(val)[:19]
            elif c == "pnl":
                val = f"${float(val):+.2f}"
            cells.append(html.Td(str(val), style=style if c == "pnl" else {}))
        rows.append(html.Tr(cells))

    return dbc.Table(
        [header, html.Tbody(rows)],
        striped=True, bordered=False, hover=True, responsive=True,
        color="dark", size="sm",
    )


if __name__ == "__main__":
    app = create_app()
    app.run(debug=False, host="0.0.0.0", port=8050)
