"""The results index page: <out>/index.html, one page that links every report and picture of a run.

The run command writes it at the end of every run (also with --only). The page is built only from what exists: the
run's own counts and sentences (the same ones the SUMMARY prints), the summary.json of each recording, and the files
that are there. No number is calculated here. Every link is relative to the results folder, so the folder can be moved
or zipped and the links still work.
"""
from __future__ import annotations

import html
import json
import os
import time
from urllib.parse import quote

from .manifest import REFERENCE, group_name
from .summary import CSS, cell

INDEX = "index.html"


def _rel(*parts: str) -> str:
    """A relative link (always with /) for the parts of a path under the results folder."""
    return "/".join(p.strip("/") for p in parts if p)


def link(out: str, rel: str, text: str) -> str:
    """<a> to rel (a path under out) when it exists, '' when it does not. A folder gets a trailing /."""
    full = os.path.join(out, *rel.split("/"))
    if not os.path.exists(full):
        return ""
    href = quote(rel, safe="/") + ("/" if os.path.isdir(full) and not rel.endswith("/") else "")
    return f'<a href="{html.escape(href, quote=True)}">{html.escape(text)}</a>'


def _recording_summary(out: str, rid: str, threshold: float) -> dict:
    path = os.path.join(out, rid, f"t{threshold:g}", f"{rid}_summary.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _amount(r) -> str:
    if r.role == REFERENCE:
        return "reference"
    if r.role == "estimate":
        return "to estimate"
    return f"{r.amount:g} {r.unit}".strip()


def _number(x) -> str:
    return "" if x is None else str(x)


def write_index(out: str, manifest_path: str, threshold: float, m, rows, checks: dict, done, skipped, est_done,
                est_missing, when: str | None = None) -> str:
    """Write <out>/index.html and return its path.

    rows: the run's analysis rows (id, status); checks: {"OK": n, "WARN": n, "FAIL": n}; done / skipped: from
    calibrate_groups; est_done / est_missing: from estimate.estimate_samples."""
    when = when or time.strftime("%Y-%m-%d %H:%M")
    esc = html.escape
    count = {s: sum(1 for r in rows if r["status"] == s)
             for s in ("analysed", "up to date", "reference", "not selected", "failed")}
    parts = [f"{count['analysed']} analysed", f"{count['up to date']} up to date",
             f"{count['reference']} reference not analysed"]
    if count["not selected"]:
        parts.append(f"{count['not selected']} not selected (--only)")
    parts.append(f"{count['failed']} failed")
    failed = [r["id"] for r in rows if r["status"] == "failed"]

    page = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Results index</title>"
            f"<style>{CSS}</style></head><body>",
            "<h1>Results index</h1>",
            f"<p class='sub'>Run of {esc(when)}. Manifest: {esc(manifest_path)}. Threshold {threshold:g}. All links "
            "are relative to this folder.</p>"]

    summary = [f"Recordings: {', '.join(parts)}."]
    if failed:
        summary.append("Failed: " + ", ".join(failed) + ".")
    check_link = link(out, "check_report.txt", "all check lines (check_report.txt)")
    page.append("<h2>Summary</h2><div class='box'>" + " ".join(esc(x) for x in summary) + "<br>"
                + esc(f"Checks: {checks.get('OK', 0)} OK, {checks.get('WARN', 0)} WARN, {checks.get('FAIL', 0)} FAIL.")
                + (f" {check_link}" if check_link else "") + "</div>")

    page.append("<h2>Calibrated groups</h2>")
    if done:
        items = []
        for d in done:
            rel = _rel(*os.path.relpath(d["report"], out).split(os.sep)) if d.get("report") else ""
            a = link(out, rel, "report") if rel else ""
            items.append(f"<li>{esc(d['sentence'])}." + (f" {a}" if a else "") + "</li>")
        page.append("<ul>" + "".join(items) + "</ul>")
    else:
        page.append("<p>No group was calibrated in this run.</p>")
    if skipped:
        page.append("<p>Not calibrated:</p><ul>" + "".join(f"<li>{esc(n)}: {esc(why)}.</li>" for n, why in skipped)
                    + "</ul>")

    page.append("<h2>Estimates</h2>")
    est_link = link(out, "estimates/report.html", "estimates report")
    if est_done:
        page.append("<ul>" + "".join(f"<li>{esc(r['line'])}.</li>" for r in est_done) + "</ul>")
        if est_link:
            page.append(f"<p>{est_link}</p>")
    else:
        text = "No sample to estimate in this run."
        if est_link:
            stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(os.path.join(out, "estimates",
                                                                                                    "report.html"))))
            text += f" The last estimates report (written {stamp}) is still there:"
        page.append(f"<p>{esc(text)}" + (f" {est_link}" if est_link else "") + "</p>")
    if est_missing:
        page.append("<p>Not estimated:</p><ul>" + "".join(f"<li>{esc(str(s))}: {esc(why)}.</li>"
                                                          for s, why in est_missing) + "</ul>")

    page.append("<h2>Recordings</h2>")
    head = ["Id", "Material", "Amount", "Valid peaks", "Clusters", "Overview picture", "Strips"]
    body = []
    for r in m.itertuples():
        s = _recording_summary(out, r.id, threshold)
        overview = link(out, _rel(r.id, f"t{threshold:g}", f"{r.id}_overview.png"), "overview")
        strips = link(out, _rel(r.id, "strips"), "strips")
        body.append("<tr>" + cell(r.id) + cell(group_name(r.material, r.concentration)) + cell(_amount(r))
                    + cell(_number(s.get("peaks_valid"))) + cell(_number(s.get("clusters_valid")))
                    + f"<td>{overview}</td><td>{strips}</td></tr>")
    page.append("<table><tr>" + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr>" + "".join(body) + "</table>")
    page.append("<p class='small'>Valid peaks and clusters come from each recording's summary.json at this "
                "threshold; a blank cell means there is no result for it. A long id is cut; point at it to see it "
                "in full.</p>")
    page.append("</body></html>")

    path = os.path.join(out, INDEX)
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(page))
    return path
