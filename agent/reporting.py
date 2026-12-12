"""Save reports to disk (JSON for machines, Markdown for people)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agent.report_builder import report_to_markdown
from schemas.report_schema import FinalReport


def save_report(report: FinalReport, out_dir: str | Path = "reports") -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    j, m = out / f"report_{stamp}.json", out / f"report_{stamp}.md"
    j.write_text(report.model_dump_json(indent=2))
    m.write_text(report_to_markdown(report))
    return j, m


def save_html_report(report: FinalReport, figures: dict[str, str | Path] | None = None,
                     out_path: str | Path = "reports/report.html") -> Path:
    """Single self-contained HTML file (charts embedded as base64). Easy to open or print to PDF."""
    import base64
    import html

    md_text = report_to_markdown(report)
    try:
        import markdown
        body = markdown.markdown(md_text, extensions=["tables"])
    except ImportError:  # still usable without the optional dependency
        body = "<pre>" + html.escape(md_text) + "</pre>"

    figs_html = ""
    for name, path in (figures or {}).items():
        data = base64.b64encode(Path(path).read_bytes()).decode()
        figs_html += (f"<h3>{html.escape(name.replace('_', ' ').title())}</h3>"
                      f"<img alt='{html.escape(name)}' src='data:image/png;base64,{data}'>")
    css = ("body{font-family:system-ui,Arial,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;"
           "line-height:1.5;color:#222}table{border-collapse:collapse;margin:1rem 0;width:100%}"
           "th,td{border:1px solid #ccc;padding:6px 8px;text-align:left;vertical-align:top;font-size:.9rem}"
           "th{background:#f0f2f6}img{max-width:100%;border:1px solid #ddd;margin:.5rem 0}"
           "code{background:#f4f4f4;padding:1px 4px}")
    doc = (f"<!doctype html><html><head><meta charset='utf-8'><title>VisionLab report</title>"
           f"<style>{css}</style></head><body>{body}"
           f"{'<h2>Figures</h2>' + figs_html if figs_html else ''}</body></html>")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
