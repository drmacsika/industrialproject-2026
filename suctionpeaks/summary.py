"""Plain-language results: a short statement of the estimate, and a one-page HTML report.

The statement says what was estimated, how big, how far off it can be, and whether the number can be trusted. It does
not leave the reader to work it out from a table.
"""
from __future__ import annotations

import base64
import html
import os


def fmt(x: float, unit: str = "") -> str:
    """2.0 g, 0.66 g: one decimal from 1 upwards, two below 1."""
    s = f"{x:.1f}" if abs(x) >= 1 else f"{x:.2f}"
    return f"{s} {unit}".strip()


def result_statement(what: str, unit: str, estimate: float, typical_error: float, worst_error: float,
                     amount_range, recordings, cross, validity: str, item: str = "recording", headline_note: str = "",
                     warnings=(), notes=()) -> str:
    """The RESULT block. recordings: [(name, number of peak clusters)]; cross: [(label, value)].
    headline_note is added in brackets to the first line; warnings follow the first line; notes come just before the
    validity line."""
    lo, hi = max(0.0, estimate - typical_error), estimate + typical_error
    n = len(recordings)
    names = ", ".join(f"{nm} ({c} peak clusters)" for nm, c in recordings)
    lines = ["RESULT",
             f"  Estimated {what}: {fmt(estimate, unit)}" + (f" ({headline_note})" if headline_note else "")]
    lines += [f"  {w}" for w in warnings]
    lines += [f"  Likely between {fmt(lo)} and {fmt(hi, unit)} (typical error of this method: {fmt(typical_error, unit)}; "
              f"largest error in our tests: {fmt(worst_error, unit)}).",
              f"  Based on {n} {item if n == 1 else (item + 'es' if item.endswith('s') else item + 's')}: {names}."]
    if amount_range:
        a, b = amount_range
        if a - typical_error <= estimate <= b + typical_error:
            lines.append(f"  Inside the range we calibrated ({a:g} to {b:g} {unit}): yes.")
        else:
            lines.append(f"  Inside the range we calibrated ({a:g} to {b:g} {unit}): NO. {fmt(estimate, unit)} is outside it, "
                         "so treat this as a rough guess, not a measurement.")
    if cross:
        lines.append("  Cross-check with the other ways of measuring: "
                     + " and ".join(f"{fmt(v, unit)} ({lab})" for lab, v in cross) + ".")
    lines += [f"  {x}" for x in notes]
    lines.append(f"  {validity}")
    bar = "=" * 70
    return "\n".join([bar] + lines + [bar])


# ------------------------------------------------------------------ one-page HTML report
CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:920px;margin:32px auto;padding:0 18px;color:#22303f;line-height:1.5}
h1{font-size:26px;margin:0 0 4px 0}h2{font-size:18px;margin:28px 0 8px 0;color:#1B2A4A}
.sub{color:#5a6675;margin:0 0 18px 0}
.box{background:#eef5f2;border-left:5px solid #2F6F5E;padding:14px 18px;border-radius:6px;font-size:17px}
table{border-collapse:collapse;width:100%;margin:8px 0}th,td{border-bottom:1px solid #d8dde3;padding:6px 10px;text-align:right}
th:first-child,td:first-child{text-align:left}th{background:#f3f4f6}
.warn{background:#fdf3e7;border-left:5px solid #C97C3D;padding:10px 16px;border-radius:6px}
img{max-width:100%;height:auto}ol,ul{padding-left:22px}.small{color:#5a6675;font-size:13px}
"""


NAME_LIMIT = 32                 # a longer name in a table is cut to this many characters, with the full name on hover
MARK = " *"                     # the "methods disagree" marker after a sample name; kept when the name is cut


def short_name(text) -> tuple[str, str]:
    """(text shown, full text for the title attribute, or '' when nothing was cut). A name longer than NAME_LIMIT
    characters is shown as its first NAME_LIMIT characters and '...'. A trailing MARK stays after the '...'."""
    s, mark = str(text), ""
    if s.endswith(MARK):
        s, mark = s[: -len(MARK)], MARK
    if len(s) <= NAME_LIMIT:
        return s + mark, ""
    return s[:NAME_LIMIT] + "..." + mark, s


def cell(text, inner_html: str | None = None) -> str:
    """One table cell. Long text is cut (see short_name) and the full text goes in the title attribute.
    inner_html: ready-made HTML to show instead of the text (the title still comes from the text)."""
    shown, full = short_name(text)
    title = f' title="{html.escape(full, quote=True)}"' if full else ""
    return f"<td{title}>{inner_html if inner_html is not None else html.escape(shown)}</td>"


def _table(headers, rows) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(cell(c) for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _embedded_png(path: str, alt: str) -> str:
    if not (path and os.path.exists(path)):
        return ""
    with open(path, "rb") as f:
        return (f'<img alt="{html.escape(alt, quote=True)}" src="data:image/png;base64,'
                + base64.b64encode(f.read()).decode("ascii") + '">')


def write_report(path: str, title: str, subtitle: str, one_sentence: str, steps, table_title: str, headers, rows,
                 figure_png: str, limits, warning: str = "", footer: str = "", caption: str = "", table_note: str = "",
                 figure_title: str = "Estimated against true",
                 figure_note: str = "The dotted line is a perfect estimate. ", extra_figures=()) -> None:
    """Write a self-contained HTML page (the figure is embedded, so the single file can be sent or printed).
    table_note is a short paragraph under the table (none by default). extra_figures: [(title, png path, note)],
    each shown after the first figure in the same way (none by default)."""
    img = _embedded_png(figure_png, "estimated against true amount")
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
             f"<style>{CSS}</style></head><body>",
             f"<h1>{html.escape(title)}</h1><p class='sub'>{html.escape(subtitle)}</p>",
             f"<div class='box'>{html.escape(one_sentence)}</div>"]
    if warning:
        parts.append(f"<p class='warn'>{html.escape(warning)}</p>")
    parts.append("<h2>How an estimate is made</h2><ol>" + "".join(f"<li>{html.escape(s)}</li>" for s in steps) + "</ol>")
    parts.append(f"<h2>{html.escape(table_title)}</h2>" + _table(headers, rows))
    if table_note:
        parts.append(f"<p class='small'>{html.escape(table_note)}</p>")
    parts.append(f"<h2>{html.escape(figure_title)}</h2>" + img + "<p class='small'>" + html.escape(figure_note)
                 + html.escape(caption) + "</p>")
    for title_x, png_x, note_x in extra_figures:
        parts.append(f"<h2>{html.escape(title_x)}</h2>" + _embedded_png(png_x, title_x) + "<p class='small'>"
                     + html.escape(note_x) + "</p>")
    parts.append("<h2>Limits</h2><ul>" + "".join(f"<li>{html.escape(s)}</li>" for s in limits) + "</ul>")
    if footer:
        parts.append(f"<p class='small'>{html.escape(footer)}</p>")
    parts.append("</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(parts))
