"""Local research dashboard: a small web app for browsing saved runs.

Serves on localhost only (no external exposure). Lists every recorded run,
renders a detail page per run, and overlays equity curves (normalized to %
return) so strategies can be compared side by side. Zero dependencies and
zero JavaScript — plain HTML forms and inline SVG.
"""
from __future__ import annotations

import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

from .report import BASE_CSS, _drawdown_series, _line_chart, _metric_cards
from .store import DEFAULT_RESULTS_DIR, load_run, load_runs

PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]

EXTRA_CSS = """
  .badge { display: inline-block; padding: 1px 8px; border-radius: 999px;
           font-size: 11px; font-weight: 600; }
  .badge.backtest { background: #e0e7ff; color: #3730a3; }
  .badge.walk_forward { background: #d1fae5; color: #065f46; }
  .legend { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 10px;
            font-size: 13px; }
  .legend .swatch { display: inline-block; width: 12px; height: 12px;
                    border-radius: 3px; margin-right: 6px;
                    vertical-align: -1px; }
  button { background: #2563eb; color: #fff; border: 0; border-radius: 8px;
           padding: 8px 16px; font-size: 14px; cursor: pointer;
           margin-top: 12px; }
  a { color: #2563eb; }
  td.num { font-variant-numeric: tabular-nums; }
  code { background: #eef0f3; padding: 2px 6px; border-radius: 6px;
         font-size: 12px; }
"""


def _page(title: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{BASE_CSS}{EXTRA_CSS}</style></head>
<body><div class="wrap">{body}</div></body></html>"""


def _pct_series(curve: list) -> list[float]:
    start = curve[0][1]
    if start == 0:
        return [0.0 for _ in curve]
    return [(e / start - 1.0) * 100.0 for _, e in curve]


def _compare_chart(series: list[tuple[str, list[float]]],
                   width: int = 880, height: int = 300) -> str:
    series = [(label, vals) for label, vals in series if len(vals) >= 2]
    if not series:
        return "<p class='muted'>Selected runs have no equity data.</p>"
    pad_l, pad_r, pad_t, pad_b = 70, 16, 14, 10
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    everything = [v for _, vals in series for v in vals]
    lo, hi = min(everything), max(everything)
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    span = hi - lo

    grid, labels = [], []
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * (1 - frac)
        grid.append(f"<line x1='{pad_l}' y1='{y:.1f}' "
                    f"x2='{pad_l + plot_w}' y2='{y:.1f}' class='grid'/>")
        labels.append(f"<text x='{pad_l - 8}' y='{y + 4:.1f}' class='axis' "
                      f"text-anchor='end'>{lo + span * frac:+.1f}%</text>")

    lines, legend = [], []
    for i, (label, vals) in enumerate(series):
        color = PALETTE[i % len(PALETTE)]
        n = len(vals)
        pts = " ".join(
            f"{pad_l + j / (n - 1) * plot_w:.1f},"
            f"{pad_t + (1 - (v - lo) / span) * plot_h:.1f}"
            for j, v in enumerate(vals)
        )
        lines.append(f"<polyline points='{pts}' fill='none' "
                     f"stroke='{color}' stroke-width='1.8'/>")
        legend.append(f"<span><span class='swatch' "
                      f"style='background:{color}'></span>"
                      f"{html.escape(label)} ({vals[-1]:+.2f}%)</span>")

    return (f"<svg viewBox='0 0 {width} {height}' role='img'>"
            f"{''.join(grid)}{''.join(labels)}{''.join(lines)}</svg>"
            f"<div class='legend'>{''.join(legend)}</div>")


def render_index(runs: list[dict], selected_ids: list[str] = ()) -> str:
    if not runs:
        body = ("<h1>Forex research dashboard</h1>"
                "<p class='muted'>No runs recorded yet.</p>"
                "<div class='panel'><p>Run a backtest and it will appear here "
                "automatically:</p><code>python scripts/run_backtest.py "
                "--strategy ma_crossover --synthetic 5000</code></div>")
        return _page("Forex research dashboard", body)

    selected_set = set(selected_ids)
    selected = [r for r in runs if r["id"] in selected_set]
    compare_html = ""
    if selected:
        series = [
            (f"{r['strategy']}{' (WF/OOS)' if r['kind'] == 'walk_forward' else ''} "
             f"{r['created'][:16]}", _pct_series(r["equity_curve"]))
            for r in selected if r["equity_curve"]
        ]
        compare_html = (f"<h2>Comparison — % return</h2>"
                        f"<div class='panel'>{_compare_chart(series)}</div>")

    rows = []
    for run in runs:
        m = run["metrics"]
        checked = " checked" if run["id"] in selected_set else ""
        pf = m["profit_factor"]
        pf_text = "∞" if pf == float("inf") else f"{pf:.2f}"
        ret = m["total_return"] * 100
        rows.append(
            "<tr>"
            f"<td><input type='checkbox' name='compare' "
            f"value='{html.escape(run['id'], quote=True)}'{checked}></td>"
            f"<td>{run['created'][:16].replace('T', ' ')}</td>"
            f"<td><span class='badge {run['kind']}'>"
            f"{'walk-fwd OOS' if run['kind'] == 'walk_forward' else 'backtest'}"
            f"</span></td>"
            f"<td>{html.escape(run['strategy'])}</td>"
            f"<td class='muted'>{html.escape(run['source'][:36])}</td>"
            f"<td class='num {'good' if ret >= 0 else 'bad'}'>{ret:+.2f}%</td>"
            f"<td class='num'>{m['sharpe']:.2f}</td>"
            f"<td class='num'>-{m['max_drawdown'] * 100:.1f}%</td>"
            f"<td class='num'>{m['win_rate'] * 100:.0f}%</td>"
            f"<td class='num'>{pf_text}</td>"
            f"<td class='num'>{m['num_trades']}</td>"
            f"<td><a href='/run/{quote(run['id'])}'>view</a></td>"
            "</tr>"
        )
    body = f"""<h1>Forex research dashboard</h1>
<p class="muted">{len(runs)} recorded run(s). Tick runs and press Compare to
overlay their equity curves. Trust walk-forward (OOS) rows over plain
backtests.</p>
{compare_html}
<h2>All runs</h2>
<form method="get" action="/">
<table>
<thead><tr><th></th><th>When</th><th>Kind</th><th>Strategy</th><th>Data</th>
<th>Return</th><th>Sharpe</th><th>Max DD</th><th>Win</th><th>PF</th>
<th>Trades</th><th></th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
<button type="submit">Compare selected</button>
</form>"""
    return _page("Forex research dashboard", body)


def _folds_table(folds: list[dict]) -> str:
    rows = []
    for fold in folds:
        ret = fold["oos_return"] * 100
        rows.append(
            "<tr>"
            f"<td>[{fold['test_start']}:{fold['test_end']}]</td>"
            f"<td><code>{html.escape(str(fold['params']))}</code></td>"
            f"<td class='num'>{fold['train_sharpe']:.2f}</td>"
            f"<td class='num {'good' if ret >= 0 else 'bad'}'>{ret:+.2f}%</td>"
            f"<td class='num'>{fold['oos_sharpe']:.2f}</td>"
            "</tr>"
        )
    return f"""<h2>Walk-forward folds</h2>
<table><thead><tr><th>Test window</th><th>Chosen params</th>
<th>Train Sharpe</th><th>OOS return</th><th>OOS Sharpe</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>"""


def _stored_trades_table(record: dict) -> str:
    rows = []
    for t in record["trades"]:
        cls = "good" if t["pnl"] > 0 else "bad"
        rows.append(
            "<tr>"
            f"<td>{t['entry_time'][:16].replace('T', ' ')}</td>"
            f"<td>{'LONG' if t['side'] == 1 else 'SHORT'}</td>"
            f"<td class='num'>{t['entry_price']:.5f}</td>"
            f"<td class='num'>{t['exit_price']:.5f}</td>"
            f"<td>{html.escape(t['reason'])}</td>"
            f"<td class='num {cls}'>{t['pnl']:+,.2f}</td>"
            "</tr>"
        )
    note = ""
    if record["total_trades"] > len(record["trades"]):
        note = (f"<p class='muted'>Showing last {len(record['trades'])} of "
                f"{record['total_trades']} trades.</p>")
    return f"""<h2>Trades</h2>{note}
<table><thead><tr><th>Entry time</th><th>Side</th><th>Entry</th><th>Exit</th>
<th>Exit reason</th><th>P&amp;L</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>"""


def render_run_page(record: dict) -> str:
    kind = ("Walk-forward (out-of-sample)" if record["kind"] == "walk_forward"
            else "Backtest")
    curve = record["equity_curve"]
    charts = "<p class='muted'>No equity data recorded.</p>"
    if len(curve) >= 2:
        values = [e for _, e in curve]
        labels = (curve[0][0][:16].replace("T", " "),
                  curve[-1][0][:16].replace("T", " "))
        charts = f"""<h2>Equity curve</h2>
<div class="panel">{_line_chart(values, labels, "#2563eb", "#dbeafe")}</div>
<h2>Drawdown</h2>
<div class="panel">{_line_chart(_drawdown_series(values), labels, "#dc2626",
                                "#fee2e2", fmt=lambda v: f"{v:.1f}%")}</div>"""
    folds = _folds_table(record["folds"]) if record.get("folds") else ""
    body = f"""<p><a href="/">&larr; all runs</a></p>
<h1>{kind}: {html.escape(record['strategy'])}</h1>
<p class="muted">{html.escape(record['source'])} &middot;
{record['created'][:19].replace('T', ' ')} UTC &middot;
params <code>{html.escape(str(record['params']))}</code></p>
<div class="cards">{_metric_cards(record['metrics'])}</div>
{charts}
{folds}
{_stored_trades_table(record)}"""
    return _page(f"{record['strategy']} — {kind}", body)


class DashboardHandler(BaseHTTPRequestHandler):
    results_dir = DEFAULT_RESULTS_DIR

    def _send(self, code: int, body: str) -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 (stdlib API name)
        parsed = urlparse(self.path)
        if parsed.path == "/":
            selected = parse_qs(parsed.query).get("compare", [])
            self._send(200, render_index(load_runs(self.results_dir), selected))
        elif parsed.path.startswith("/run/"):
            record = load_run(unquote(parsed.path[len("/run/"):]),
                              self.results_dir)
            if record is None:
                self._send(404, _page("Not found", "<h1>Run not found</h1>"
                                      "<p><a href='/'>&larr; all runs</a></p>"))
            else:
                self._send(200, render_run_page(record))
        else:
            self._send(404, _page("Not found", "<h1>404</h1>"
                                  "<p><a href='/'>&larr; all runs</a></p>"))

    def log_message(self, *args) -> None:  # keep the terminal quiet
        pass


def serve(results_dir: str = DEFAULT_RESULTS_DIR, port: int = 8000) -> None:
    """Serve the dashboard on localhost. Blocks until Ctrl+C."""
    handler = type("BoundHandler", (DashboardHandler,),
                   {"results_dir": results_dir})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"Dashboard running at http://127.0.0.1:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
