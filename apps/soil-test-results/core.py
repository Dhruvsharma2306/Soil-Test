"""Soil Test Results & Trends - data access, report calculations and export builders.

UI-independent logic shared by the Dash app (app.py). Ported unchanged from the
original Streamlit app, with Streamlit caching replaced by a small TTL cache.

Data:   rav_dlh_dev.bi.soil_test_results (daily snapshot, refreshed by job 487876576122326)
Ranges: rav_dlh_dev.bi.vw_soil_test_optimum_ranges
"""
import functools
import html
import io
import math
import os
import re
import threading
import time

import pandas as pd
import plotly.graph_objects as go
from databricks import sql
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config

WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID")
GENIE_SPACE_ID = os.getenv("GENIE_SPACE_ID")
RESULTS_TABLE = "rav_dlh_dev.bi.soil_test_results"
RANGES_VIEW = "rav_dlh_dev.bi.vw_soil_test_optimum_ranges"
FIRST_YEAR = 2022  # snapshot data starts 2022-01-01
DEFAULT_CORE_LENGTH = "7.5 cm"
CAVEAT = ("The trend describes the selected samples tested in each year; "
          "changes in the samples tested may influence the result.")

# OPEX / Ravensdown palette (matches assets/style.css)
COLORS = {
    "green": "#1f5f2e", "dark": "#123d21", "lime": "#8cc63f", "mint": "#e7f1e5",
    "pale": "#f4f8f2", "ink": "#17231b", "muted": "#617064", "bad": "#b3261e",
    "good": "#207a3c", "line": "#d8e2d7",
}
GREEN, RED = COLORS["green"], COLORS["bad"]   # sample points / annual average line
BAND, BAND_ECON = "#dcefd2", "#b5d98f"         # optimum (biological) / economic bands
FONT = "Inter, Segoe UI, Arial"

_cfg = None


def cfg() -> Config:
    global _cfg
    if _cfg is None:
        _cfg = Config()
    return _cfg


def ttl_cache(seconds: int):
    """Thread-safe memoisation with expiry (replacement for st.cache_data)."""
    def deco(fn):
        store, lock = {}, threading.Lock()

        @functools.wraps(fn)
        def wrapper(*args):
            now = time.time()
            with lock:
                hit = store.get(args)
                if hit and now - hit[0] < seconds:
                    return hit[1]
            value = fn(*args)
            with lock:
                store[args] = (now, value)
                if len(store) > 256:  # keep memory bounded
                    for k in sorted(store, key=lambda k: store[k][0])[:64]:
                        store.pop(k, None)
            return value
        return wrapper
    return deco


# ---------------------------------------------------------------- data access
@functools.lru_cache(maxsize=1)
def workspace_client() -> WorkspaceClient:
    return WorkspaceClient()


def run_query(statement: str, params: dict | None = None) -> pd.DataFrame:
    """Run a parameterised SQL statement on the app's SQL warehouse."""
    c = cfg()
    with sql.connect(
        server_hostname=c.host.replace("https://", "").rstrip("/"),
        http_path=f"/sql/1.0/warehouses/{WAREHOUSE_ID}",
        credentials_provider=lambda: c.authenticate,
    ) as conn, conn.cursor() as cur:
        cur.execute(statement, params or {})
        return cur.fetchall_arrow().to_pandas()


@ttl_cache(3600)
def load_filter_options() -> pd.DataFrame:
    return run_query(f"""
        SELECT DISTINCT farm_type, customer_segment, agri_manager_name, core_length,
               CAST(customer_number AS BIGINT) AS customer_number, customer_name
        FROM {RESULTS_TABLE}
        WHERE test_value IS NOT NULL AND cal_year IS NOT NULL""")


@ttl_cache(86400)
def load_ranges() -> pd.DataFrame:
    return run_query(f"SELECT * FROM {RANGES_VIEW}")


@ttl_cache(3600)
def load_farm_results(customer_number: int, core_length: str, year_from: int, year_to: int) -> pd.DataFrame:
    return run_query(f"""
        SELECT test_name_full, name AS sample_name,
               CAST(if_sample_number AS STRING) AS if_sample_number,
               CAST(cal_year AS INT) AS cal_year,
               CAST(test_value AS DOUBLE) AS test_value,
               farm_type, customer_name
        FROM {RESULTS_TABLE}
        WHERE customer_number = :customer_number AND core_length = :core_length
          AND cal_year BETWEEN :year_from AND :year_to
          AND test_value IS NOT NULL AND cal_year IS NOT NULL""",
        {"customer_number": int(customer_number), "core_length": core_length,
         "year_from": int(year_from), "year_to": int(year_to)})


# ------------------------------------------------------- report calculations
def is_ph(test: str) -> bool:
    return str(test).strip().upper() == "PH"


def display_value(test: str, value):
    """Report rounding: pH FLOOR(x*10)/10, other tests FLOOR(x+0.5)."""
    if value is None or pd.isna(value):
        return None
    value = round(float(value), 8)  # guard against binary float noise at boundaries
    if is_ph(test):
        return math.floor(value * 10 + 1e-9) / 10.0
    return float(math.floor(value + 0.5 + 1e-9))


def fmt(test: str, value) -> str:
    v = display_value(test, value)
    if v is None:
        return ""
    return f"{v:.1f}" if is_ph(test) else f"{v:.0f}"


def compute_stats(df: pd.DataFrame):
    """Same logic as the report: average per sample name and year first, then annual stats."""
    sample_year = (
        df.groupby(["test_name_full", "sample_name", "cal_year"], as_index=False)
        .agg(sample_year_avg=("test_value", "mean"),
             if_sample_numbers=("if_sample_number", lambda s: ", ".join(sorted(set(s.dropna())))))
    )
    annual = (
        sample_year.groupby(["test_name_full", "cal_year"])["sample_year_avg"]
        .agg(total_sample_names="count", average="mean", median="median",
             std_deviation=lambda s: s.std(ddof=1), result_range=lambda s: s.max() - s.min())
        .reset_index()
    )
    return sample_year, annual


def farm_type_group(farm_type) -> str:
    return "DAIRY" if str(farm_type or "").strip().upper() == "DAIRY" else "NON-DAIRY"


def build_chart(test: str, sample_year: pd.DataFrame, annual: pd.DataFrame, rng) -> go.Figure:
    fig = go.Figure()
    if rng is not None:
        if pd.notna(rng["biological_low"]):  # dairy Olsen P: two bands
            fig.add_hrect(y0=rng["biological_low"], y1=rng["biological_high"],
                          fillcolor=BAND, line_width=0, layer="below")
            fig.add_hrect(y0=rng["economic_low"], y1=rng["economic_high"],
                          fillcolor=BAND_ECON, opacity=0.8, line_width=0, layer="below")
        else:
            fig.add_hrect(y0=rng["optimum_low"], y1=rng["optimum_high"],
                          fillcolor=BAND, line_width=0, layer="below")

    pts = sample_year[sample_year["test_name_full"] == test]
    fig.add_trace(go.Scatter(
        x=pts["cal_year"].astype(str), y=pts["sample_year_avg"], mode="markers", name=test,
        marker=dict(color=GREEN, size=8, line=dict(color="#ffffff", width=1)),
        customdata=list(zip(pts["sample_name"], pts["if_sample_numbers"],
                            [fmt(test, v) for v in pts["sample_year_avg"]])),
        hovertemplate="Sample %{customdata[0]}<br>Lab no. %{customdata[1]}<br>Value %{customdata[2]}<extra></extra>",
    ))

    avg = annual[annual["test_name_full"] == test].sort_values("cal_year")
    labels = [fmt(test, v) for v in avg["average"]]
    fig.add_trace(go.Scatter(
        x=avg["cal_year"].astype(str), y=avg["average"], mode="lines+markers+text",
        name=f"Average {test}", line=dict(color=RED, width=2.5), marker=dict(color=RED, size=7),
        text=labels, textposition="top left", textfont=dict(color=RED, size=12),
        hovertemplate="Average %{text}<extra></extra>",
    ))

    years = [str(y) for y in sorted(avg["cal_year"].unique())]
    fig.update_layout(
        title=dict(text=rng["chart_title"] if rng is not None else test, x=0.5,
                   font=dict(size=15, color=COLORS["dark"])),
        height=420, margin=dict(l=48, r=20, t=56, b=40),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family=FONT, size=12, color=COLORS["ink"]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0.5, xanchor="center"),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT)),
    )
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=years,
                     linecolor=COLORS["line"])
    fig.update_yaxes(gridcolor="#e6ece5", zerolinecolor=COLORS["line"])
    return fig


def summary_table(test: str, annual: pd.DataFrame) -> pd.DataFrame:
    a = annual[annual["test_name_full"] == test].sort_values("cal_year")
    rows = {
        "Total Sample Names": [str(int(v)) for v in a["total_sample_names"]],
        "Average": [fmt(test, v) for v in a["average"]],
        "Median": [fmt(test, v) for v in a["median"]],
        "Std Deviation": [fmt(test, v) for v in a["std_deviation"]],
        "Range": [fmt(test, v) for v in a["result_range"]],
    }
    return pd.DataFrame(rows, index=a["cal_year"].astype(str)).T


# ------------------------------------------------------------ report export
def _range_text(test, low, high) -> str:
    return f"{fmt(test, low)}–{fmt(test, high)}"


def range_status(test: str, annual: pd.DataFrame, rng) -> str:
    """'good' / 'watch' / 'bad' for the latest annual average vs the optimum (for the status pill)."""
    a = annual[annual["test_name_full"] == test].sort_values("cal_year")
    if a.empty or rng is None or pd.isna(rng["optimum_low"]):
        return "none"
    lv = display_value(test, a.iloc[-1]["average"])
    lo, hi = float(rng["optimum_low"]), float(rng["optimum_high"])
    if pd.notna(rng["biological_low"]):
        lo, hi = float(rng["biological_low"]), float(rng["economic_high"])
    if lo <= lv <= hi:
        return "good"
    return "bad" if lv < lo else "watch"


def test_commentary(test: str, sample_year: pd.DataFrame, annual: pd.DataFrame, rng) -> str:
    """Brief rule-based commentary: trend of the annual average, latest year vs optimum, sample coverage."""
    a = annual[annual["test_name_full"] == test].sort_values("cal_year")
    if a.empty:
        return ""
    last = a.iloc[-1]
    ly, lv = int(last["cal_year"]), display_value(test, last["average"])
    parts = []
    if len(a) > 1:
        first = a.iloc[0]
        fy, fv = int(first["cal_year"]), display_value(test, first["average"])
        diff = lv - fv
        # stable = less than one display step (pH 0.1, others 1) or within 5% of the first year
        stable = abs(diff) < 0.1 if is_ph(test) else (abs(diff) < 1 or (fv and abs(diff) / abs(fv) <= 0.05))
        if stable:
            parts.append(f"The annual average {test} has been broadly stable, at {fmt(test, lv)} in {ly} "
                         f"compared with {fmt(test, fv)} in {fy}.")
        else:
            word = "increased" if diff > 0 else "decreased"
            parts.append(f"The annual average {test} has {word} from {fmt(test, fv)} in {fy} to {fmt(test, lv)} in {ly}.")
    else:
        parts.append(f"Results are available for {ly} only, with an annual average {test} of {fmt(test, lv)}.")

    if rng is not None and pd.notna(rng["optimum_low"]):
        lo, hi = float(rng["optimum_low"]), float(rng["optimum_high"])
        if pd.notna(rng["biological_low"]):  # dairy Olsen P
            bl, bh = float(rng["biological_low"]), float(rng["biological_high"])
            el, eh = float(rng["economic_low"]), float(rng["economic_high"])
            if lv < bl:
                pos = f"below the biological optimum ({_range_text(test, bl, bh)})"
            elif lv < el:
                pos = f"within the biological optimum ({_range_text(test, bl, bh)})"
            elif lv <= eh:
                pos = f"within the economic optimum ({_range_text(test, el, eh)})"
            else:
                pos = f"above the economic optimum ({_range_text(test, el, eh)})"
        else:
            where = "below" if lv < lo else ("above" if lv > hi else "within")
            pos = f"{where} the optimum range ({_range_text(test, lo, hi)})"
        parts.append(f"The {ly} average is {pos}.")
        pts = sample_year[(sample_year["test_name_full"] == test) & (sample_year["cal_year"] == ly)]
        vals = [display_value(test, v) for v in pts["sample_year_avg"]]
        inside = sum(1 for v in vals if v is not None and lo <= v <= hi)
        parts.append(f"{inside} of {len(vals)} sample names tested in {ly} were within the "
                     f"{_range_text(test, lo, hi)} optimum range.")

    if len(a) > 1 and int(a.iloc[0]["total_sample_names"]) != int(last["total_sample_names"]):
        parts.append(f"The number of sample names tested changed from {int(a.iloc[0]['total_sample_names'])} "
                     f"to {int(last['total_sample_names'])}, which may influence the trend.")
    return " ".join(parts)


def chart_png(test: str, sample_year: pd.DataFrame, annual: pd.DataFrame, rng) -> bytes:
    """Static version of the on-screen chart for the PDF/Word export."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    avg = annual[annual["test_name_full"] == test].sort_values("cal_year")
    years = [int(y) for y in avg["cal_year"]]
    xpos = {y: i for i, y in enumerate(years)}
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    if rng is not None:
        if pd.notna(rng["biological_low"]):
            ax.axhspan(float(rng["biological_low"]), float(rng["biological_high"]), color=BAND, zorder=0)
            ax.axhspan(float(rng["economic_low"]), float(rng["economic_high"]), color=BAND_ECON, alpha=0.8, zorder=0)
        else:
            ax.axhspan(float(rng["optimum_low"]), float(rng["optimum_high"]), color=BAND, zorder=0)
    pts = sample_year[sample_year["test_name_full"] == test]
    ax.scatter([xpos[int(y)] for y in pts["cal_year"]], pts["sample_year_avg"].astype(float),
               color=GREEN, s=18, label=test, zorder=3)
    ax.plot(range(len(years)), avg["average"].astype(float), color=RED, marker="o", markersize=4,
            linewidth=2, label=f"Average {test}", zorder=4)
    for i, v in enumerate(avg["average"]):
        ax.annotate(fmt(test, v), (i, float(v)), textcoords="offset points", xytext=(-8, 6),
                    ha="right", color=RED, fontsize=9)
    ax.set_xticks(range(len(years)), [str(y) for y in years])
    ax.set_xlim(-0.5, len(years) - 0.5)
    ax.grid(axis="y", color="#e6ece5")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(rng["chart_title"] if rng is not None else test, fontsize=11, color=COLORS["dark"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def export_pages(tests, sample_year, annual, farm_ranges) -> list:
    pages = []
    for test in tests:
        rng = farm_ranges.loc[test] if test in farm_ranges.index else None
        pages.append({"test": test, "png": chart_png(test, sample_year, annual, rng),
                      "table": summary_table(test, annual),
                      "commentary": test_commentary(test, sample_year, annual, rng)})
    return pages


def genie_export_prompt(title: str, subtitle: str, tests, annual: pd.DataFrame, farm_ranges, samples_note: str) -> str:
    """Prompt for the Genie commentary page, grounded in exactly the figures shown in the report."""
    lines = [f"Write agronomic trend commentary for the soil test report of {title} ({subtitle}; {samples_note}).",
             "Use ONLY the figures below - do not run a query. For each test, under a heading with the test name, "
             "write 2-3 sentences covering the direction and size of change in the annual average, the latest "
             "average and median against the optimum range, the spread (std deviation / range) and any change in "
             "the number of sample names. Then add a heading 'Overall summary' with 3-5 bullet points on the key "
             "findings and which nutrients are furthest from optimum. Use plain markdown (headings, bullets, bold). "
             "Do not recommend specific fertiliser products or rates.", ""]
    for test in tests:
        rng = farm_ranges.loc[test] if test in farm_ranges.index else None
        label = rng["optimum_label"] if rng is not None else "no optimum range"
        lines.append(f"{test} ({label}):")
        a = annual[annual["test_name_full"] == test].sort_values("cal_year")
        for r in a.itertuples():
            lines.append(f"  {int(r.cal_year)}: sample names {int(r.total_sample_names)}, average {fmt(test, r.average)}, "
                         f"median {fmt(test, r.median)}, std dev {fmt(test, r.std_deviation) or 'n/a'}, "
                         f"range {fmt(test, r.result_range)}")
    lines += ["", f"End with this caveat: {CAVEAT}"]
    return "\n".join(lines)


def genie_commentary_text(prompt: str) -> str:
    """Ask the Genie space in a fresh conversation and return its text answer."""
    w = workspace_client()
    msg = w.genie.start_conversation_and_wait(GENIE_SPACE_ID, prompt)
    texts = [att.text.content for att in (msg.attachments or []) if att.text and att.text.content]
    return "\n\n".join(texts).strip()


def ask_genie(prompt: str, conversation_id: str | None):
    """Send a message to the Genie space (continuing a conversation if given).

    Returns (conversation_id, parts) where parts are JSON-serialisable dicts:
    {"type": "text", "content"} or {"type": "query", "description", "sql", "columns", "rows", "error"}.
    """
    w = workspace_client()
    if conversation_id:
        msg = w.genie.create_message_and_wait(GENIE_SPACE_ID, conversation_id, prompt)
    else:
        msg = w.genie.start_conversation_and_wait(GENIE_SPACE_ID, prompt)
    conversation_id = msg.conversation_id
    message_id = getattr(msg, "message_id", None) or msg.id
    parts = []
    for att in msg.attachments or []:
        if att.text and att.text.content:
            parts.append({"type": "text", "content": att.text.content})
        if att.query:
            part = {"type": "query", "description": att.query.description or "",
                    "sql": att.query.query, "columns": [], "rows": [], "error": None}
            try:
                res = w.genie.get_message_attachment_query_result(
                    GENIE_SPACE_ID, conversation_id, message_id, att.attachment_id)
                sr = res.statement_response
                part["columns"] = [c.name for c in sr.manifest.schema.columns]
                part["rows"] = (sr.result.data_array or [])[:200]
            except Exception as exc:  # show the SQL even if the result cannot be fetched
                part["error"] = f"Could not fetch query result: {exc}"
            parts.append(part)
    if not parts:
        parts.append({"type": "text", "content": "Genie returned no answer. Try rephrasing the question."})
    return conversation_id, parts


def _md_blocks(text: str) -> list:
    """Very small markdown reader: headings, bullets and paragraphs."""
    blocks = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            blocks.append(("h", s.lstrip("#").strip()))
        elif s[:2] in ("- ", "* ", "• "):
            blocks.append(("li", s[2:].strip()))
        else:
            blocks.append(("p", s))
    return blocks


def _md_inline_pdf(s: str) -> str:
    s = html.escape(s, quote=False)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def _md_runs_docx(para, s: str):
    for chunk in re.split(r"(\*\*.+?\*\*)", s):
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            para.add_run(chunk[2:-2]).bold = True
        elif chunk:
            para.add_run(chunk)


GENIE_PAGE_TITLE = "Trend commentary (generated by Genie)"


def build_pdf(pages: list, title: str, subtitle: str, genie_text: str | None = None) -> bytes:
    """One landscape A4 page per test: chart, summary table, commentary, caveat; optional Genie page at the end."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                            topMargin=1.2 * cm, bottomMargin=1.2 * cm, title=title)
    ss = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=ss["Heading2"], spaceAfter=2, textColor=colors.HexColor(COLORS["dark"]))
    small = ParagraphStyle("s", parent=ss["Normal"], fontSize=8.5, textColor=colors.HexColor(COLORS["muted"]))
    body = ParagraphStyle("b", parent=ss["Normal"], fontSize=10, leading=13)
    story = []
    for i, p in enumerate(pages):
        story += [Paragraph(title, h), Paragraph(subtitle, small), Spacer(1, 0.2 * cm),
                  Image(io.BytesIO(p["png"]), width=24 * cm, height=10.08 * cm)]
        t = p["table"]
        data = [[""] + list(t.columns)] + [[idx] + list(row) for idx, row in zip(t.index, t.values.tolist())]
        tbl = Table(data, hAlign="CENTER")
        tbl.setStyle(TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(COLORS["line"])),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(COLORS["mint"])),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(COLORS["dark"])),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("ALIGN", (1, 0), (-1, -1), "CENTER")]))
        story += [Spacer(1, 0.2 * cm), tbl, Spacer(1, 0.3 * cm),
                  Paragraph(f"<b>Commentary:</b> {p['commentary']}", body), Spacer(1, 0.1 * cm),
                  Paragraph(f"<i>{CAVEAT}</i>", small)]
        if i < len(pages) - 1:
            story.append(PageBreak())
    if genie_text:
        h3 = ParagraphStyle("h3", parent=ss["Heading4"], spaceBefore=6, spaceAfter=2)
        story += [PageBreak(), Paragraph(title, h), Paragraph(subtitle, small), Spacer(1, 0.2 * cm),
                  Paragraph(GENIE_PAGE_TITLE, ss["Heading3"])]
        for kind, s in _md_blocks(genie_text):
            if kind == "h":
                story.append(Paragraph(_md_inline_pdf(s), h3))
            elif kind == "li":
                story.append(Paragraph(_md_inline_pdf(s), body, bulletText="•"))
            else:
                story.append(Paragraph(_md_inline_pdf(s), body))
    doc.build(story)
    return buf.getvalue()


def build_docx(pages: list, title: str, subtitle: str, genie_text: str | None = None) -> bytes:
    """Word version of the PDF: one landscape page per test; optional Genie page at the end."""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.shared import Cm, Pt

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(1.5)
    sec.top_margin = sec.bottom_margin = Cm(1.2)
    doc.styles["Normal"].font.size = Pt(10)
    for i, p in enumerate(pages):
        doc.add_heading(title, level=2)
        sub = doc.add_paragraph(subtitle)
        sub.runs[0].font.size = Pt(8.5)
        doc.add_picture(io.BytesIO(p["png"]), width=Cm(24))
        t = p["table"]
        tbl = doc.add_table(rows=len(t.index) + 1, cols=len(t.columns) + 1)
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, col in enumerate(t.columns, start=1):
            tbl.cell(0, j).text = str(col)
        for r, (idx, row) in enumerate(zip(t.index, t.values.tolist()), start=1):
            tbl.cell(r, 0).text = str(idx)
            for j, v in enumerate(row, start=1):
                tbl.cell(r, j).text = str(v)
        for row in tbl.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        run.font.size = Pt(8.5)
        para = doc.add_paragraph()
        para.add_run("Commentary: ").bold = True
        para.add_run(p["commentary"])
        cav = doc.add_paragraph().add_run(CAVEAT)
        cav.italic, cav.font.size = True, Pt(8.5)
        if i < len(pages) - 1:
            doc.add_page_break()
    if genie_text:
        doc.add_page_break()
        doc.add_heading(title, level=2)
        sub = doc.add_paragraph(subtitle)
        sub.runs[0].font.size = Pt(8.5)
        doc.add_heading(GENIE_PAGE_TITLE, level=3)
        for kind, s in _md_blocks(genie_text):
            if kind == "h":
                doc.add_heading(s.replace("**", ""), level=4)
            elif kind == "li":
                _md_runs_docx(doc.add_paragraph(style="List Bullet"), s)
            else:
                _md_runs_docx(doc.add_paragraph(), s)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
