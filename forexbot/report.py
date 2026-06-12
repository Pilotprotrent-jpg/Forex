"""Self-contained HTML backtest reports — open in any browser, no server needed.

Charts are inline SVG and styles are inline CSS, so the generated file has no
external dependencies and can be shared, emailed, or kept as a research log.
"""
from __future__ import annotations

import html
import math
from datetime import datetime, timezone

from .backtest import BacktestResult

MAX_TRADE_ROWS = 100


def _scale(points: list[float], lo: float, hi: float, size: float,
           invert: bool = False) -> list[float]:
    span = (hi - lo) or 1.0
    scaled = [(p - lo) / span * size for p in points]
    return [size - s for s in scaled] if invert else scaled


def _line_chart(values: list[float], labels: tuple[str, str],
                color: str, fill: str, fmt=lambda v: f"{v:,.0f}",
                width: int = 880, height: int = 260) -> str:
    if len(values) < 2:
        return "<p class='muted'>Not enough data to chart.</p>"
    pad_l, pad_r, pad_t, pad_b = 70, 16, 14, 28
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    lo, hi = min(values), max(values)
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    xs = _scale(list(range(len(values))), 0, len(values) - 1, plot_w)
    ys = _scale(values, lo, hi, plot_h, invert=True)
    pts = " ".join(f"{pad_l + x:.1f},{pad_t + y:.1f}" for x, y in zip(xs, ys))
    area = (f"{pad_l:.1f},{pad_t + plot_h:.1f} {pts} "
            f"{pad_l + plot_w:.1f},{pad_t + plot_h:.1f}")
    grid_lines, axis_labels = [], []
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * (1 - frac)
        value = lo + (hi - lo) * frac
        grid_lines.append(f"<line x1='{pad_l}' y1='{y:.1f}' "
                          f"x2='{pad_l + plot_w}' y2='{y:.1f}' class='grid'/>")
        axis_labels.append(f"<text x='{pad_l - 8}' y='{y + 4:.1f}' "
                           f"class='axis' text-anchor='end'>{fmt(value)}</text>")
    start_label, end_label = (html.escape(s) for s in labels)
    return f"""<svg viewBox="0 0 {width} {height}" role="img">
  {''.join(grid_lines)}
  <polygon points="{area}" fill="{fill}"/>
  <polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8"/>
  {''.join(axis_labels)}
  <text x="{pad_l}" y="{height - 8}" class="axis">{start_label}</text>
  <text x="{pad_l + plot_w}" y="{height - 8}" class="axis" text-anchor="end">{end_label}</text>
</svg>"""


def _drawdown_series(equity: list[float]) -> list[float]:
    peak, out = -math.inf, []
    for value in equity:
        peak = max(peak, value)
        out.append((value - peak) / peak * 100.0 if peak > 0 else 0.0)
    return out


def _metric_cards(metrics: dict) -> str:
    pf = metrics["profit_factor"]
    cards = [
        ("Total return", f"{metrics['total_return'] * 100:+.2f}%",
         metrics["total_return"] >= 0),
        ("Final equity", f"{metrics['final_equity']:,.2f}", None),
        ("Sharpe", f"{metrics['sharpe']:.2f}", metrics["sharpe"] > 0),
        ("Max drawdown", f"-{metrics['max_drawdown'] * 100:.2f}%", False),
        ("Win rate", f"{metrics['win_rate'] * 100:.1f}%", None),
        ("Profit factor", "∞" if math.isinf(pf) else f"{pf:.2f}",
         (None if math.isinf(pf) else pf >= 1.0)),
        ("Trades", f"{metrics['num_trades']}", None),
        ("Expectancy/trade", f"{metrics['expectancy']:+,.2f}",
         metrics["expectancy"] >= 0),
    ]
    out = []
    for label, value, good in cards:
        cls = "" if good is None else (" good" if good else " bad")
        out.append(f"<div class='card'><div class='value{cls}'>{value}</div>"
                   f"<div class='label'>{html.escape(label)}</div></div>")
    return "".join(out)


def _trades_table(result: BacktestResult) -> str:
    closed = [t for t in result.trades if t.exit_time is not None]
    rows = []
    for trade in closed[-MAX_TRADE_ROWS:]:
        cls = "good" if trade.pnl > 0 else "bad"
        rows.append(
            "<tr>"
            f"<td>{trade.entry_time:%Y-%m-%d %H:%M}</td>"
            f"<td>{'LONG' if trade.side == 1 else 'SHORT'}</td>"
            f"<td>{trade.entry_price:.5f}</td>"
            f"<td>{trade.exit_price:.5f}</td>"
            f"<td>{html.escape(trade.reason)}</td>"
            f"<td class='{cls}'>{trade.pnl:+,.2f}</td>"
            "</tr>"
        )
    note = (f"<p class='muted'>Showing last {MAX_TRADE_ROWS} of "
            f"{len(closed)} trades.</p>" if len(closed) > MAX_TRADE_ROWS else "")
    return f"""{note}<table>
<thead><tr><th>Entry time</th><th>Side</th><th>Entry</th><th>Exit</th>
<th>Exit reason</th><th>P&amp;L</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>"""


def render_report(result: BacktestResult, metrics: dict, title: str,
                  subtitle: str = "") -> str:
    curve = result.equity_curve
    equity = [v for _, v in curve]
    span = (f"{curve[0][0]:%Y-%m-%d %H:%M}", f"{curve[-1][0]:%Y-%m-%d %H:%M}") \
        if curve else ("", "")
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ font: 15px/1.5 -apple-system, "Segoe UI", Roboto, sans-serif;
         margin: 0; background: #f5f6f8; color: #1f2430; }}
  .wrap {{ max-width: 940px; margin: 0 auto; padding: 28px 20px 60px; }}
  h1 {{ margin: 0 0 4px; font-size: 26px; }}
  h2 {{ margin: 34px 0 12px; font-size: 18px; }}
  .muted {{ color: #6b7280; font-size: 13px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
           gap: 12px; margin-top: 20px; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px;
          padding: 14px 16px; }}
  .card .value {{ font-size: 22px; font-weight: 650; }}
  .card .label {{ color: #6b7280; font-size: 12px; margin-top: 2px;
                 text-transform: uppercase; letter-spacing: .04em; }}
  .good {{ color: #047857; }}
  .bad {{ color: #b91c1c; }}
  .panel {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px;
           padding: 16px; }}
  svg {{ width: 100%; height: auto; display: block; }}
  svg .grid {{ stroke: #e5e7eb; stroke-width: 1; }}
  svg .axis {{ font-size: 11px; fill: #6b7280; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff;
          border: 1px solid #e5e7eb; border-radius: 10px; overflow: hidden;
          font-size: 13px; }}
  th, td {{ padding: 8px 12px; text-align: left;
           border-bottom: 1px solid #f0f1f3; }}
  th {{ background: #fafbfc; color: #6b7280; font-size: 12px;
       text-transform: uppercase; letter-spacing: .04em; }}
  .disclaimer {{ margin-top: 36px; padding: 14px 16px; background: #fff7ed;
                border: 1px solid #fed7aa; border-radius: 10px; font-size: 13px;
                color: #7c2d12; }}
</style></head>
<body><div class="wrap">
  <h1>{html.escape(title)}</h1>
  <p class="muted">{html.escape(subtitle)} &middot; generated {generated}</p>
  <div class="cards">{_metric_cards(metrics)}</div>
  <h2>Equity curve</h2>
  <div class="panel">{_line_chart(equity, span, "#2563eb", "#dbeafe")}</div>
  <h2>Drawdown</h2>
  <div class="panel">{_line_chart(_drawdown_series(equity), span, "#dc2626",
                                  "#fee2e2", fmt=lambda v: f"{v:.1f}%")}</div>
  <h2>Trades</h2>
  {_trades_table(result)}
  <div class="disclaimer"><strong>Read before believing:</strong> this is a
  single in-sample backtest. Validate with walk-forward analysis and judge
  only the out-of-sample numbers. Past performance does not guarantee future
  results.</div>
</div></body></html>"""


def save_report(path: str, result: BacktestResult, metrics: dict,
                title: str, subtitle: str = "") -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(render_report(result, metrics, title, subtitle))
