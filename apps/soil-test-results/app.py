"""Soil Test Results & Trends - Databricks App (Dash, OPEX look and feel).

Canned visuals replicate the Report Manager soil test results report (per-test chart of
sample points + annual average against the optimum range, and a summary table).
The Genie space "Soil Test Results & Trends" provides conversational trend commentary.
Calculations / export builders live in core.py; the theme lives in assets/style.css.
"""
import os
import uuid
from datetime import date, datetime

import pandas as pd
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

import core
from core import CAVEAT, DEFAULT_CORE_LENGTH, FIRST_YEAR

app = Dash(__name__, title="Soil Test Results & Trends", update_title=None,
           suppress_callback_exceptions=True)
server = app.server

EXPORTS: dict = {}  # export_id -> {"pdf": bytes, "docx": bytes, "name": str}
YEARS = list(range(FIRST_YEAR, date.today().year + 1))

# Default selection on page load, so the report opens straight away (override in app.yaml env).
DEFAULT_FARM_TYPE = os.getenv("DEFAULT_FARM_TYPE", "__all__")
DEFAULT_SEGMENT = os.getenv("DEFAULT_SEGMENT", "Kauri")
DEFAULT_MANAGER = os.getenv("DEFAULT_MANAGER", "Lilli Hansen")
DEFAULT_FARM = int(os.getenv("DEFAULT_FARM", "321730"))  # TAWAI TRUST


# ------------------------------------------------------------------ helpers
def opts(values):
    return [{"label": str(v), "value": v} for v in values]


def filter_cell(label, control):
    return html.Div(className="filter-cell", children=[html.Label(label, className="filter-label"), control])


def narrow(frame: pd.DataFrame, column: str, value):
    return frame if value in (None, "__all__") else frame[frame[column] == value]


def with_all(values, label="All"):
    return [{"label": label, "value": "__all__"}] + opts(sorted(values))


def selection(farm, core_length, year_from, year_to, tests, samples, labs, farm_type):
    """Load and filter the farm's results; returns None when nothing is selected/matches."""
    if not farm or not core_length:
        return None
    y0, y1 = sorted([int(year_from or FIRST_YEAR), int(year_to or YEARS[-1])])
    raw = core.load_farm_results(int(farm), core_length, y0, y1)
    if raw.empty:
        return {"empty": "No soil test results for this farm, core length and year range."}
    farm_row = raw.iloc[0]
    group = core.farm_type_group(farm_type if farm_type not in (None, "__all__") else farm_row["farm_type"])
    ranges = core.load_ranges()
    farm_ranges = ranges[ranges["farm_type_group"] == group].set_index("test_name_full")
    order = dict(farm_ranges["sort_order"].items())
    lab_numbers = {str(v).split(" | ", 1)[-1] for v in (labs or [])}
    df = raw[raw["test_name_full"].isin(tests or []) & raw["sample_name"].isin(samples or [])
             & raw["if_sample_number"].isin(lab_numbers)]
    if df.empty:
        return {"empty": "No results match the selected tests, sample names and lab sample numbers."}
    sample_year, annual = core.compute_stats(df)
    report_tests = sorted(df["test_name_full"].unique(), key=lambda t: order.get(t, 99))
    all_samples = set(raw["sample_name"].dropna().unique())
    return {
        "raw": raw, "df": df, "sample_year": sample_year, "annual": annual,
        "farm_ranges": farm_ranges, "tests": report_tests, "y0": y0, "y1": y1,
        "title": f"{farm_row['customer_name']} | {farm_row['farm_type']}",
        "subtitle": f"Farm {int(farm)} | Core length {core_length} | Test years {y0}-{y1}",
        "samples_note": ("all sample names" if set(samples or []) == all_samples
                         else "sample names " + ", ".join(sorted(samples or []))),
        "customer_name": farm_row["customer_name"], "farm_type": farm_row["farm_type"],
    }


def table_html(t: pd.DataFrame):
    head = html.Tr([html.Th("")] + [html.Th(c) for c in t.columns])
    body = [html.Tr([html.Th(idx, className="row-head")] + [html.Td(v) for v in row])
            for idx, row in zip(t.index, t.values.tolist())]
    return html.Div(className="table-scroll", children=html.Table(className="soil-table",
                                                                  children=[html.Thead(head), html.Tbody(body)]))


STATUS_TEXT = {"good": "Within optimum", "bad": "Below optimum", "watch": "Above optimum"}


def test_card(test, sel):
    rng = sel["farm_ranges"].loc[test] if test in sel["farm_ranges"].index else None
    status = core.range_status(test, sel["annual"], rng)
    header = [html.Div(className="section-head-main", children=[
        html.H2(test),
        html.P(rng["optimum_label"] if rng is not None else "No optimum range", className="subtle"),
    ])]
    if status in STATUS_TEXT:
        header.append(html.Span(STATUS_TEXT[status], className=f"status-pill status-{status}"))
    return html.Section(className="card test-card", children=[
        html.Div(className="section-head", children=header),
        html.Div(className="test-grid", children=[
            html.Div(className="chart-cell", children=dcc.Graph(
                figure=core.build_chart(test, sel["sample_year"], sel["annual"], rng),
                config={"displayModeBar": False, "responsive": True})),
            html.Div(className="side-cell", children=[
                table_html(core.summary_table(test, sel["annual"])),
                html.Div(className="commentary", children=[
                    html.Div("Commentary", className="commentary-title"),
                    html.P(core.test_commentary(test, sel["sample_year"], sel["annual"], rng)),
                ]),
                html.P(CAVEAT, className="axis-note"),
            ]),
        ]),
    ])


def render_parts(parts):
    out = []
    for p in parts:
        if p["type"] == "text":
            out.append(dcc.Markdown(p["content"], className="md"))
            continue
        if p.get("description"):
            out.append(html.P(p["description"], className="subtle"))
        if p.get("error"):
            out.append(html.P(p["error"], className="warn"))
        elif p.get("columns"):
            t = pd.DataFrame(p["rows"], columns=p["columns"]).set_index(p["columns"][0])
            t.index.name = None
            out.append(table_html(t))
        out.append(html.Details(className="sql-details", children=[
            html.Summary("SQL used"), html.Pre(p.get("sql") or "")]))
    return out


def chat_bubbles(messages):
    if not messages:
        return html.P("No commentary yet. Click Generate trend commentary to ask Genie.", className="subtle")
    return [html.Div(className=f"bubble bubble-{m['role']}", children=[
        html.Div("You" if m["role"] == "user" else "Genie", className="bubble-who"),
        *render_parts(m["parts"])]) for m in messages]


def default_selection(o: pd.DataFrame) -> dict:
    """Defaults for the filters; each falls back to All / no farm if it is not in the data."""
    d = {"farm_type": DEFAULT_FARM_TYPE, "segment": DEFAULT_SEGMENT, "manager": DEFAULT_MANAGER,
         "farm": DEFAULT_FARM}
    for key, col in (("farm_type", "farm_type"), ("segment", "customer_segment"),
                     ("manager", "agri_manager_name")):
        if d[key] != "__all__" and d[key] not in set(o[col].dropna()):
            d[key] = "__all__"
    scoped = narrow(narrow(narrow(o, "farm_type", d["farm_type"]), "customer_segment", d["segment"]),
                    "agri_manager_name", d["manager"])
    if d["farm"] not in set(scoped["customer_number"].astype(int)):
        d["farm"] = None
    return d


# ------------------------------------------------------------------- layout
def hero():
    return html.Header(id="hero", className="hero crisp-hero", children=[
        html.Div(className="crisp-topbar", children=[
            html.Div(className="crisp-context", children=[
                html.Span("Agri Insights"),
                html.Span("Select a farm", id="reportScopeLabel"),
                html.Span(id="crisp-period", children=f"Test years {FIRST_YEAR}-{YEARS[-1]}"),
            ]),
        ]),
        html.Div(className="crisp-hero-line", children=[
            html.Div(className="crisp-hero-copy", children=[
                html.Div(className="crisp-kicker-row", children=[
                    html.Span("Soil Test Report", className="crisp-kicker"),
                    html.Span(date.today().strftime("%d %B %Y"), className="briefing-date"),
                ]),
                html.H1("Soil Test Results & Trends"),
            ]),
            html.Div(className="rd-logo", children=html.Img(
                src=app.get_asset_url("ravensdown_logo.png"), alt="Ravensdown logo")),
        ]),
    ])


def layout():
    if not core.WAREHOUSE_ID or not core.GENIE_SPACE_ID:
        return html.Div([hero(), html.Main(className="wrap", children=html.Section(
            className="panel executive-panel", children=html.P(
                "App resources are not configured: add the SQL warehouse (sql-warehouse) and "
                "Genie space (genie-space) resources to the app.", className="warn")))])
    o = core.load_filter_options()
    dd = dict(clearable=False)
    d = default_selection(o)
    # Seed each dropdown with options that contain its default value: Dash 4 dropdowns clear
    # any value that is not in their options, so empty initial options would wipe the defaults.
    seg_opts, mgr_opts, farm_opts = cascade(d["farm_type"], d["segment"], d["manager"])
    core_opts, core_value = core_lengths(d["farm"])
    return html.Div(id="app-root", children=[
        dcc.Store(id="active-tab", data="report"),
        dcc.Store(id="genie-state", data={"context": None, "conversation_id": None, "messages": []}),
        dcc.Store(id="export-id"),
        dcc.Download(id="download"),
        hero(),
        html.Main(className="wrap", children=[
            html.Section(className="panel filters", children=[
                filter_cell("Test year from", dcc.Dropdown(id="f-year-from", options=opts(YEARS), value=YEARS[0], **dd)),
                filter_cell("Test year to", dcc.Dropdown(id="f-year-to", options=opts(YEARS), value=YEARS[-1], **dd)),
                filter_cell("Farm type", dcc.Dropdown(id="f-farm-type", options=with_all(o["farm_type"].dropna().unique()),
                                                      value=d["farm_type"], **dd)),
                filter_cell("Customer segment", dcc.Dropdown(id="f-segment", options=seg_opts, value=d["segment"], **dd)),
                filter_cell("Agri manager", dcc.Dropdown(id="f-manager", options=mgr_opts, value=d["manager"], **dd)),
                html.Div(className="filter-cell filter-wide", children=[
                    html.Label("Farm", className="filter-label"),
                    dcc.Dropdown(id="f-farm", options=farm_opts, value=d["farm"], searchable=True,
                                 placeholder="Type a farm name or number...")]),
                filter_cell("Core length", dcc.Dropdown(id="f-core", options=core_opts, value=core_value, **dd)),
            ]),
            html.Section(id="detail-filters", className="panel filters filters-detail", children=[
                html.Div(className="filter-cell filter-wide", children=[
                    html.Label("Test name", className="filter-label"), dcc.Dropdown(id="f-tests", multi=True)]),
                html.Div(className="filter-cell filter-wide", children=[
                    html.Label("Sample name", className="filter-label"), dcc.Dropdown(id="f-samples", multi=True)]),
                html.Div(className="filter-cell filter-wide", children=[
                    html.Label("Lab sample number", className="filter-label"), dcc.Dropdown(id="f-labs", multi=True)]),
            ]),
            dcc.Loading(type="dot", color=core.COLORS["green"], children=html.Section(
                id="exec-panel", className="panel executive-panel")),
            html.Nav(className="tabs", children=[
                html.Button("Report", id={"tab": "report"}, className="tab-btn active", n_clicks=0),
                html.Button("Trend commentary", id={"tab": "genie"}, className="tab-btn", n_clicks=0),
            ]),
            html.Div(id="tab-report", className="tab-body", children=[
                html.Section(className="card export-card", children=[
                    html.Div(className="section-head", children=[html.Div(className="section-head-main", children=[
                        html.H2("Export report"),
                        html.P("One landscape page per test with chart, summary table and commentary.",
                               className="subtle")])]),
                    dcc.Checklist(id="export-genie", className="check", value=["genie"], options=[
                        {"label": " Add a Genie trend commentary page at the end (takes up to a minute)",
                         "value": "genie"}]),
                    html.Div(className="btn-row", children=[
                        html.Button("Prepare PDF / Word export", id="btn-prepare", className="btn btn-primary"),
                        html.Button("Download PDF", id="btn-pdf", className="btn btn-light", disabled=True),
                        html.Button("Download Word", id="btn-docx", className="btn btn-light", disabled=True),
                        html.Button("Download summary (CSV)", id="btn-csv", className="btn btn-light"),
                    ]),
                    dcc.Loading(type="dot", color=core.COLORS["green"],
                                children=html.Div(id="export-msg", className="subtle export-msg")),
                ]),
                dcc.Loading(type="dot", color=core.COLORS["green"], children=html.Div(id="report-body")),
            ]),
            html.Div(id="tab-genie", className="tab-body", style={"display": "none"}, children=[
                html.Section(className="card", children=[
                    html.Div(className="section-head", children=[html.Div(className="section-head-main", children=[
                        html.H2("Trend commentary"),
                        html.P("Generated by the Genie space Soil Test Results & Trends for the farm and filters "
                               "above. Changing the filters starts a new conversation.", className="subtle")]),
                        html.Button("Generate trend commentary", id="btn-genie", className="btn btn-primary")]),
                    dcc.Loading(type="dot", color=core.COLORS["green"],
                                children=html.Div(id="chat", className="chat")),
                    html.Div(className="chat-input", children=[
                        dcc.Input(id="genie-q", type="text", debounce=False, className="text-input",
                                  placeholder="Ask a follow-up question about this farm's soil tests"),
                        html.Button("Send", id="btn-send", className="btn btn-primary"),
                    ]),
                ]),
            ]),
            html.Footer(className="footer", children=[
                html.Span("Source: rav_dlh_dev.bi.soil_test_results (refreshed daily) | "
                          "optimum ranges: rav_dlh_dev.bi.vw_soil_test_optimum_ranges"),
                html.Span(f"v2.{datetime.now():%Y%m%d}", className="footer-version"),
            ]),
        ]),
    ])


app.layout = layout


# ---------------------------------------------------------------- callbacks
@app.callback(Output("f-segment", "options"), Output("f-manager", "options"), Output("f-farm", "options"),
              Input("f-farm-type", "value"), Input("f-segment", "value"), Input("f-manager", "value"))
def cascade(farm_type, segment, manager):
    o = narrow(core.load_filter_options(), "farm_type", farm_type)
    seg_opts = with_all(o["customer_segment"].dropna().unique())
    o = narrow(o, "customer_segment", segment)
    mgr_opts = with_all(o["agri_manager_name"].dropna().unique())
    o = narrow(o, "agri_manager_name", manager)
    farms = o.drop_duplicates("customer_number").sort_values("customer_name")
    farm_opts = [{"label": f"{r.customer_name} | {r.customer_number}", "value": int(r.customer_number)}
                 for r in farms.itertuples()]
    return seg_opts, mgr_opts, farm_opts


@app.callback(Output("f-core", "options"), Output("f-core", "value"), Input("f-farm", "value"))
def core_lengths(farm):
    if not farm:
        return [], None
    o = core.load_filter_options()
    values = sorted(o.loc[o["customer_number"] == int(farm), "core_length"].dropna().unique())
    return opts(values), (DEFAULT_CORE_LENGTH if DEFAULT_CORE_LENGTH in values else (values[0] if values else None))


@app.callback(Output("f-tests", "options"), Output("f-tests", "value"),
              Output("f-samples", "options"), Output("f-samples", "value"),
              Output("f-labs", "options"), Output("f-labs", "value"),
              Input("f-farm", "value"), Input("f-core", "value"),
              Input("f-year-from", "value"), Input("f-year-to", "value"), State("f-farm-type", "value"))
def detail_options(farm, core_length, year_from, year_to, farm_type):
    if not farm or not core_length:
        return [], [], [], [], [], []
    y0, y1 = sorted([int(year_from), int(year_to)])
    raw = core.load_farm_results(int(farm), core_length, y0, y1)
    if raw.empty:
        return [], [], [], [], [], []
    ranges = core.load_ranges()
    group = core.farm_type_group(farm_type if farm_type not in (None, "__all__") else raw.iloc[0]["farm_type"])
    order = dict(ranges[ranges["farm_type_group"] == group].set_index("test_name_full")["sort_order"].items())
    tests = sorted(raw["test_name_full"].unique(), key=lambda t: order.get(t, 99))
    samples = sorted(raw["sample_name"].dropna().unique())
    lab = raw[["cal_year", "if_sample_number"]].drop_duplicates().sort_values(["cal_year", "if_sample_number"])
    labs = [f"{r.cal_year} | {r.if_sample_number}" for r in lab.itertuples()]
    return opts(tests), tests, opts(samples), samples, opts(labs), labs


FILTERS = [Input("f-farm", "value"), Input("f-core", "value"), Input("f-year-from", "value"),
           Input("f-year-to", "value"), Input("f-tests", "value"), Input("f-samples", "value"),
           Input("f-labs", "value"), Input("f-farm-type", "value")]
FILTER_STATES = [State(i.component_id, i.component_property) for i in FILTERS]


@app.callback(Output("exec-panel", "children"), Output("report-body", "children"),
              Output("reportScopeLabel", "children"), Output("crisp-period", "children"),
              Output("export-id", "data"), Output("export-msg", "children", allow_duplicate=True),
              *FILTERS, prevent_initial_call="initial_duplicate")
def render_report(*args):
    reset = (None, "")
    if not args[0]:
        return ([html.H2("Select a farm"), html.P("Choose a farm in the filters above to see its soil test "
                                                  "results.", className="executive-message")],
                None, "Select a farm", f"Test years {FIRST_YEAR}-{YEARS[-1]}", *reset)
    sel = selection(*args)
    if sel is None:
        raise PreventUpdate
    if "empty" in sel:
        return [html.H2("No results"), html.P(sel["empty"], className="warn")], None, no_update, no_update, *reset
    statuses = [core.range_status(t, sel["annual"], sel["farm_ranges"].loc[t] if t in sel["farm_ranges"].index
                                  else None) for t in sel["tests"]]
    n_in = statuses.count("good")
    n_rated = sum(s != "none" for s in statuses)
    pill = "status-good" if n_in == n_rated else ("status-watch" if n_in >= n_rated / 2 else "status-bad")
    n_samples = sel["sample_year"]["sample_name"].nunique()
    exec_panel = [
        html.Div(className="executive-header", children=[
            html.Div(className="executive-title", children=[
                html.H2(sel["title"]),
                html.P(sel["subtitle"], className="subtle"),
            ]),
            html.Span(f"{n_in} of {n_rated} tests within optimum (latest year)",
                      className=f"status-pill {pill}"),
        ]),
        html.Div(className="kpi-row", children=[
            html.Div(className="kpi", children=[html.Span("Tests"), html.Strong(len(sel["tests"]))]),
            html.Div(className="kpi", children=[html.Span("Sample names"), html.Strong(n_samples)]),
            html.Div(className="kpi", children=[html.Span("Lab samples"),
                                                html.Strong(sel["df"]["if_sample_number"].nunique())]),
            html.Div(className="kpi", children=[html.Span("Test years"),
                                                html.Strong(sel["annual"]["cal_year"].nunique())]),
        ]),
    ]
    cards = [test_card(t, sel) for t in sel["tests"]]
    return (exec_panel, cards, sel["customer_name"], f"Test years {sel['y0']}-{sel['y1']}", *reset)


@app.callback(Output("active-tab", "data"), Input({"tab": ALL}, "n_clicks"), prevent_initial_call=True)
def pick_tab(_):
    if not ctx.triggered_id:
        raise PreventUpdate
    return ctx.triggered_id["tab"]


@app.callback(Output({"tab": ALL}, "className"), Output("tab-report", "style"), Output("tab-genie", "style"),
              Input("active-tab", "data"))
def show_tab(tab):
    classes = ["tab-btn active" if t["id"]["tab"] == tab else "tab-btn" for t in ctx.outputs_list[0]]
    show, hide = {"display": "block"}, {"display": "none"}
    return classes, (show if tab == "report" else hide), (show if tab == "genie" else hide)


@app.callback(Output("export-id", "data", allow_duplicate=True), Output("export-msg", "children"),
              Input("btn-prepare", "n_clicks"), State("export-genie", "value"), *FILTER_STATES,
              prevent_initial_call=True)
def prepare_export(_, genie_opt, *filters):
    sel = selection(*filters)
    if not sel or "empty" in sel:
        return None, "Select a farm with results first."
    notes, genie_text = [], None
    if genie_opt:
        try:
            genie_text = core.genie_commentary_text(core.genie_export_prompt(
                sel["title"], sel["subtitle"], sel["tests"], sel["annual"], sel["farm_ranges"], sel["samples_note"]))
            if not genie_text:
                notes.append("Genie returned no commentary; the export has no Genie page.")
        except Exception as exc:
            notes.append(f"Genie commentary could not be generated, exporting without it: {exc}")
    pages = core.export_pages(sel["tests"], sel["sample_year"], sel["annual"], sel["farm_ranges"])
    export_id = uuid.uuid4().hex
    if len(EXPORTS) > 50:
        EXPORTS.pop(next(iter(EXPORTS)))
    EXPORTS[export_id] = {
        "name": f"soil_test_report_{int(filters[0])}_{sel['y0']}_{sel['y1']}",
        "pdf": core.build_pdf(pages, sel["title"], sel["subtitle"], genie_text),
        "docx": core.build_docx(pages, sel["title"], sel["subtitle"], genie_text),
    }
    msg = f"Export ready: {len(pages)} test page(s)" + (" plus Genie commentary." if genie_text else ".")
    return export_id, " ".join([msg] + notes)


@app.callback(Output("btn-pdf", "disabled"), Output("btn-docx", "disabled"), Input("export-id", "data"))
def toggle_downloads(export_id):
    ready = bool(export_id and export_id in EXPORTS)
    return not ready, not ready


@app.callback(Output("download", "data"), Input("btn-pdf", "n_clicks"), Input("btn-docx", "n_clicks"),
              Input("btn-csv", "n_clicks"), State("export-id", "data"), *FILTER_STATES,
              prevent_initial_call=True)
def download(_pdf, _docx, _csv, export_id, *filters):
    which = ctx.triggered_id
    if which == "btn-csv":
        sel = selection(*filters)
        if not sel or "empty" in sel:
            raise PreventUpdate
        return dcc.send_data_frame(sel["annual"].to_csv, f"soil_test_summary_{int(filters[0])}.csv", index=False)
    exp = EXPORTS.get(export_id or "")
    if not exp:
        raise PreventUpdate
    if which == "btn-pdf":
        return dcc.send_bytes(exp["pdf"], f"{exp['name']}.pdf")
    return dcc.send_bytes(exp["docx"], f"{exp['name']}.docx")


@app.callback(Output("genie-state", "data"), Output("chat", "children"), Output("genie-q", "value"),
              Input("btn-genie", "n_clicks"), Input("btn-send", "n_clicks"), Input("genie-q", "n_submit"),
              *FILTERS, State("genie-q", "value"), State("genie-state", "data"))
def genie_chat(_gen, _send, _submit, farm, core_length, year_from, year_to, tests, samples, labs, farm_type,
               question, state):
    context = [farm, core_length, year_from, year_to, tests, samples, labs, farm_type]
    if not state or state.get("context") != context:
        state = {"context": context, "conversation_id": None, "messages": []}
    trigger = ctx.triggered_id
    if trigger not in ("btn-genie", "btn-send", "genie-q"):
        return state, chat_bubbles(state["messages"]), no_update
    if not farm or not core_length:
        return state, html.P("Select a farm first.", className="warn"), no_update
    y0, y1 = sorted([int(year_from), int(year_to)])
    if trigger == "btn-genie":
        sel = selection(*context)
        samples_note = sel["samples_note"] if sel and "empty" not in sel else "all sample names"
        name = sel["title"] if sel and "empty" not in sel else str(farm)
        shown = prompt = (
            f"Write trend commentary for farm {name.split(' | ')[0]} | {farm} "
            f"(farm type {name.split(' | ')[-1]}), core length {core_length}, test years {y0} to {y1}, "
            f"tests: {', '.join(tests or [])}, {samples_note}. Cover each test in display order: direction of the "
            f"annual average, latest year average and median versus the optimum range, spread and outliers, and "
            f"changes in Total Sample Names. Finish with the standard caveat.")
    else:
        if not (question or "").strip():
            raise PreventUpdate
        shown = question.strip()
        prompt = f"{shown} (farm {farm}, core length {core_length}, years {y0}-{y1})"
    try:
        conv_id, parts = core.ask_genie(prompt, state["conversation_id"])
        state["conversation_id"] = conv_id
        state["messages"] += [{"role": "user", "parts": [{"type": "text", "content": shown}]},
                              {"role": "assistant", "parts": parts}]
    except Exception as exc:
        return state, [*chat_bubbles(state["messages"]),
                       html.P(f"Genie request failed: {exc}", className="warn")], no_update
    return state, chat_bubbles(state["messages"]), ""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("DATABRICKS_APP_PORT", "8000")), debug=False)
