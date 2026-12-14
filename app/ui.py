"""Presentation only: theme CSS and HTML/chart helpers for the dashboard."""
import base64
from html import escape
from pathlib import Path

import plotly.express as px
import streamlit as st

TONE = {"NOMINAL": "#2dd4bf", "ADVISORY": "#f5b942", "CRITICAL": "#ff6b6b", "info": "#38d6f5"}
LABELS = {"heart_rate_bpm": ("Heart rate", "bpm"), "bp_systolic_mmhg": ("Systolic BP", "mmHg"),
          "bp_diastolic_mmhg": ("Diastolic BP", "mmHg"), "blood_glucose_mgdl": ("Glucose", "mg/dL"),
          "body_temp_c": ("Body temperature", "°C"), "sleep_hours": ("Sleep", "h"),
          "mood_score_1_10": ("Mood", "/10"), "exercise_minutes": ("Exercise", "min"),
          "daily_radiation_msv": ("Daily dose", "mSv")}

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Semi+Condensed:wght@600;700&display=swap');
.stApp{background:#07111f;font-family:Barlow,system-ui,sans-serif}
.stApp p,.stApp label,.stApp button,.stApp input{font-family:Barlow,system-ui,sans-serif}
h1,h2,h3,.bx-title,.bx-val{font-family:'Barlow Semi Condensed',Barlow,sans-serif!important;letter-spacing:.01em}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1500px;padding:2.5rem 2rem 2rem}
section[data-testid="stSidebar"]{background:#0a1628;border-right:1px solid #1d3450}
section[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:.5rem .7rem;border:1px solid #1d3450;border-radius:6px}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){border-color:#38d6f5;background:#10283f}
.stTabs [data-baseweb="tab-list"]{gap:.25rem;background:#0d1b2e;border:1px solid #1d3450;border-radius:8px;padding:.3rem;overflow-x:auto}
.stTabs [data-baseweb="tab"]{height:2.5rem;padding:0 1.1rem;border-radius:6px;color:#8fa6c0}
.stTabs [aria-selected="true"]{background:#14314d;color:#38d6f5}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.stButton button,.stFormSubmitButton button{border:1px solid #2a6f8f;background:#0f2a42;border-radius:6px;font-weight:600}
.stButton button:hover,.stFormSubmitButton button:hover{border-color:#38d6f5;color:#38d6f5}
div[data-testid="stForm"],div[data-testid="stVerticalBlockBorderWrapper"]:has(.bx-alert){border-color:#1d3450;border-radius:8px;background:#0d1b2e}
div[data-testid="stDataFrame"],div[data-testid="stPlotlyChart"]{border:1px solid #1d3450;border-radius:8px;overflow:hidden}
.bx-head{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.8rem;border-bottom:1px solid #1d3450;padding-bottom:.9rem;margin-bottom:.4rem}
.bx-title{font-size:1.9rem;font-weight:700}.bx-sub{color:#8fa6c0;font-size:.9rem}
.bx-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(var(--min,170px),1fr));gap:.75rem;margin:.4rem 0 1rem}
.bx-card{background:#0d1b2e;border:1px solid #1d3450;border-top:3px solid var(--tone);border-radius:8px;padding:.85rem 1rem}
.bx-val{font-size:1.7rem;font-weight:600;line-height:1.25}.bx-val small{font-size:.9rem;color:#8fa6c0;margin-left:.25rem}
.bx-pill{display:inline-block;color:var(--tone);border:1px solid var(--tone);border-radius:999px;padding:.05rem .65rem;font-size:.8rem;font-weight:600}
.bx-row{display:flex;justify-content:space-between;align-items:center;gap:.5rem}
.bx-alert{border-left:4px solid var(--tone);padding-left:.9rem}
</style>"""


def html(body: str) -> None:
    st.markdown(body, unsafe_allow_html=True)


def pill(level: str) -> str:
    return f'<span class="bx-pill" style="--tone:{TONE.get(level, TONE["info"])}">{escape(level)}</span>'


def card(label, value, unit="", tone="info", extra="") -> str:
    return (f'<div class="bx-card" style="--tone:{TONE[tone]}"><div class="bx-sub">{escape(str(label))}</div>'
            f'<div class="bx-val">{escape(str(value))}<small>{escape(unit)}</small></div>{extra}</div>')


def grid(cards, min_px: int = 170) -> None:
    html(f'<div class="bx-grid" style="--min:{min_px}px">{"".join(cards)}</div>')


def fmt(row, var) -> str:
    value = row.get(var)
    if value is None or value != value:
        return "n/a"
    return f"{value:.2f}" if var in ("body_temp_c", "daily_radiation_msv") else f"{value:.0f}" if var != "sleep_hours" else f"{value:.1f}"


MEANING = {"NOMINAL": "No concerns flagged in this record.",
           "ADVISORY": "Worth a closer look: recheck and keep monitoring.",
           "CRITICAL": "A measurement crossed a critical limit. Check now."}

GUIDE = """
- **Nominal:** no detector or threshold rule flagged the record.
- **Advisory:** a detector noticed a change, or a measurement crossed an advisory limit.
- **Critical:** a measurement crossed a critical limit.
- **EWMA drift:** a gradual move away from the astronaut's usual level.
- **CUSUM shift:** small changes that add up over several sols.
- **Multivariate T² outlier:** an unusual combination of measurements.

These are research indicators, not diagnoses.
"""


def severity_trend(data):
    """Records flagged per sol, by severity."""
    flagged = data[data.severity != "NOMINAL"]
    counts = flagged.groupby(["sol_index", "severity"]).size().reset_index(name="crew")
    fig = px.bar(counts, x="sol_index", y="crew", color="severity", color_discrete_map=TONE,
                 category_orders={"severity": ["CRITICAL", "ADVISORY"]})
    fig.update_layout(height=220, paper_bgcolor="#0d1b2e", plot_bgcolor="#0d1b2e",
                      font=dict(family="Barlow, sans-serif", color="#dce8f5"), margin=dict(l=20, r=20, t=30, b=20),
                      legend=dict(title="", orientation="h", y=1.18, x=0),
                      xaxis=dict(title="Sol", range=[data.sol_index.min() - .5, data.sol_index.max() + .5]),
                      yaxis=dict(title="Crew flagged", dtick=1, gridcolor="#1d3450"))
    return fig


def crew_card(r) -> str:
    stats = "".join(f'<div class="bx-row"><span class="bx-sub">{LABELS[v][0]}</span><span>{fmt(r, v)} {LABELS[v][1]}</span></div>'
                    for v in ("heart_rate_bpm", "body_temp_c", "sleep_hours", "daily_radiation_msv"))
    return (f'<div class="bx-card" style="--tone:{TONE[r["severity"]]}"><div class="bx-row">'
            f'<span class="bx-val">{escape(str(r["astronaut_id"]))}</span>{pill(r["severity"])}</div>'
            f'<div class="bx-sub">Sol {int(r["sol_index"])}, pattern: {escape(str(r["possible_pattern"]).replace("_", " "))}</div>'
            f'<div style="margin-top:.35rem">{MEANING[r["severity"]]}</div><hr style="margin:.6rem 0;border-color:#1d3450">{stats}</div>')


def style_chart(fig, var):
    name, unit = LABELS[var]
    fig.update_traces(line=dict(color=TONE["info"], width=2.5), marker=dict(size=7, color=TONE["NOMINAL"]))
    fig.update_layout(title=name, height=390, paper_bgcolor="#0d1b2e", plot_bgcolor="#0d1b2e",
                      font=dict(family="Barlow, sans-serif", color="#dce8f5"), margin=dict(l=20, r=20, t=55, b=20),
                      xaxis=dict(title="Sol", gridcolor="#1d3450"), yaxis=dict(title=unit, gridcolor="#1d3450"))
    return fig


# --- Mission-control layout (presentation only) ---
_EARTH = base64.b64encode((Path(__file__).parent / "assets" / "earth.jpg").read_bytes()).decode()
CREW_COLORS = ["#3ea8ff", "#f5b942", "#2dd4bf", "#b794f6", "#ff8fab", "#a3e635"]

CSS += """<style>
.stApp{background:radial-gradient(1200px 500px at 70% 0,#0c2342 0,#050f20 70%)}
.block-container{padding:1rem 1.4rem}
section[data-testid="stSidebar"]{background:linear-gradient(#0a1a33,#06101f);border-right:1px solid #1f5c8a}
section[data-testid="stSidebar"] .stButton button{width:100%;justify-content:flex-start;background:transparent;border-color:transparent}
section[data-testid="stSidebar"] button[kind="primary"],section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]{background:#0f3a68;border-color:#38d6f5;box-shadow:0 0 14px #38d6f555;color:#fff}
.bx-card,.bx-panel,div[data-testid="stVerticalBlockBorderWrapper"]:has(div[data-testid="stPlotlyChart"]){border-color:#1f4e78;box-shadow:0 0 16px #38d6f51f}
.bx-panel{background:linear-gradient(160deg,#0d2140,#08162c);border:1px solid #1f4e78;border-radius:12px;padding:.9rem 1rem;margin-bottom:.8rem;overflow-x:auto}
.bx-kpi{border-top-width:1px;border-color:var(--tone);border-radius:12px;box-shadow:0 0 18px color-mix(in srgb,var(--tone) 25%,transparent)}
.bx-hero{min-height:150px;border:1px solid #1f4e78;border-radius:14px;padding:1.2rem 1.5rem;display:flex;gap:2rem;flex-wrap:wrap;align-items:flex-start;background:linear-gradient(90deg,#06142bf2 25%,#06142b55),url(data:image/jpeg;base64,EARTH) right center/cover}
.bx-hero .bx-title{font-size:2.3rem;line-height:1.1}.bx-cyan{color:#38d6f5;font-size:1.05rem}
.bx-table{width:100%;border-collapse:collapse;white-space:nowrap}.bx-table th{color:#9fc0e0;font-weight:500;text-align:left}
.bx-table th,.bx-table td{padding:.55rem .6rem;border:0;border-bottom:1px solid #17385c}
.bx-av{display:inline-grid;place-items:center;width:2.2rem;height:2.2rem;border-radius:50%;border:1px solid #38d6f5;background:#123a63;margin-right:.6rem;font-weight:600}
.bx-item{border-left:3px solid var(--tone);padding:.2rem 0 .2rem .7rem;margin:.6rem 0}
.bx-steps{display:flex;justify-content:space-between;border-top:2px solid #38d6f5;margin-top:1rem;padding-top:.5rem;text-align:center}
</style>""".replace("EARTH", _EARTH)


def spark(values, color, width=110, height=28) -> str:
    v = [float(n) for n in values if n == n and n is not None]
    if len(v) < 2:
        return ""
    lo, span = min(v), (max(v) - min(v)) or 1
    points = " ".join(f"{i * width / (len(v) - 1):.1f},{height - 3 - (n - lo) / span * (height - 6):.1f}" for i, n in enumerate(v))
    return (f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}"><polyline fill="none" '
            f'stroke="{color}" stroke-width="2" points="{points}"/></svg>')


def hero(mission, source, latest, stamp) -> str:
    worst = "info"
    if latest is not None:
        worst = next((l for l in ("CRITICAL", "ADVISORY") if (latest.severity == l).any()), "NOMINAL")
    state = "No data" if worst == "info" else f"Crew status: {worst.lower()}"
    return (f'<div class="bx-hero"><div><div class="bx-title">BioAstra Sentinel</div><div class="bx-cyan">Deep space mission control</div></div>'
            f'<div><b>Mission: {escape(mission)}</b><div class="bx-sub">ID BAS-{"ISS" if mission == "ISS" else "MARS"}</div></div>'
            f'<span class="bx-pill" style="--tone:{TONE[worst]}">{state}</span>'
            f'<div style="margin-left:auto;text-align:right"><b>{escape(source)} data</b><div class="bx-sub">Updated {stamp} UTC</div></div></div>')


def kpis(data, latest) -> str:
    sols = sorted(data.sol_index.unique())
    cards = [("Crew monitored", len(latest), "info", data.groupby("sol_index").size())]
    for level in ("ADVISORY", "CRITICAL"):
        trend = (data.severity == level).groupby(data.sol_index).sum().reindex(sols)
        cards.append((f"{level.title()} crew", int((latest.severity == level).sum()), level, trend))
    share = (data.severity == "NOMINAL").groupby(data.sol_index).mean()
    cards.append(("Nominal records", f"{(data.severity == 'NOMINAL').mean():.1%}", "NOMINAL", share))
    return '<div class="bx-grid" style="--min:200px">' + "".join(
        f'<div class="bx-card bx-kpi" style="--tone:{TONE[t]}"><div class="bx-sub">{n}</div><div class="bx-row">'
        f'<span class="bx-val" style="font-size:2.2rem">{v}</span>{spark(s, TONE[t])}</div></div>' for n, v, t, s in cards) + "</div>"


def crew_table(data, latest) -> str:
    rows = ""
    for _, r in latest.iterrows():
        aid = str(r["astronaut_id"])
        pattern = str(r["possible_pattern"]).replace("_", " ")
        tone = TONE[r["severity"]]
        cells = "".join(f"<td>{fmt(r, v)} {LABELS[v][1]}</td>" for v in
                        ("heart_rate_bpm", "body_temp_c", "sleep_hours", "daily_radiation_msv"))
        rows += (f'<tr><td><span class="bx-av">{escape(aid[-2:])}</span>{escape(aid)}</td><td>{pill(r["severity"])}</td>{cells}'
                 f'<td>{"None identified" if pattern == "unknown" else escape(pattern.capitalize())}</td>'
                 f'<td>{spark(data[data.astronaut_id == r["astronaut_id"]].heart_rate_bpm, tone)}</td></tr>')
    heads = ["Astronaut", "Health status", "Heart rate", "Temperature", "Sleep", "Daily dose", "Pattern", "HR trend"]
    return ('<div class="bx-panel"><div class="bx-title" style="font-size:1.3rem">Crew status</div><table class="bx-table"><tr>'
            + "".join(f"<th>{h}</th>" for h in heads) + f"</tr>{rows}</table></div>")


def trend_chart(data, var):
    fig = px.line(data, x="sol_index", y=var, color="astronaut_id", markers=True, color_discrete_sequence=CREW_COLORS)
    fig.update_layout(height=270, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Barlow, sans-serif", color="#dce8f5"), margin=dict(l=55, r=10, t=30, b=40),
                      legend=dict(title="", orientation="h", y=1.18, x=0),
                      xaxis=dict(title="Sol", gridcolor="#17385c"), yaxis=dict(title=LABELS[var][1], gridcolor="#17385c"))
    return fig


def insights(latest, delay) -> str:
    items = [(r["severity"], f'{r["astronaut_id"]}: {r["severity"].lower()} at sol {int(r["sol_index"])}', r["action"])
             for _, r in latest[latest.severity != "NOMINAL"].iterrows()]
    calm = int((latest.severity == "NOMINAL").sum())
    if calm:
        items.append(("NOMINAL", f"{calm} of {len(latest)} crew nominal", "Latest records raised no flags."))
    items.append(("info", f"One-way light delay: {delay:.0f} min", "Applies to queued Earth-Link messages."))
    return '<div class="bx-panel"><div class="bx-title" style="font-size:1.3rem">Recent insights</div>' + "".join(
        f'<div class="bx-item" style="--tone:{TONE[t]}"><b>{escape(head)}</b><div class="bx-sub">{escape(body)}</div></div>'
        for t, head, body in items) + "</div>"


def link_status(rows, last_sent) -> str:
    steps = "".join(f'<div><div class="bx-val">{sum(r["status"] == k for r in rows)}</div><div class="bx-sub">{k}</div></div>'
                    for k in ("Queued", "In-Transit", "Acknowledged"))
    return ('<div class="bx-panel"><div class="bx-title" style="font-size:1.3rem">Earth-Link status</div>'
            f'<div class="bx-cyan">Simulated link</div><div class="bx-sub">Last transmission: {last_sent}</div>'
            f'<div class="bx-sub">Queue: {len(rows)} messages</div><div class="bx-steps">{steps}</div></div>')

CSS += """<style>
[data-testid="stSidebarHeader"]{height:2rem;margin-bottom:0}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.45rem}
div[data-testid="stPlotlyChart"]{border:0;overflow:visible}
</style>"""

CSS += """<style>
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0rem !important;
}
section[data-testid="stSidebar"] .stMarkdown .bx-sub{margin-bottom:.9rem}
section[data-testid="stSidebar"] .stButton button>div{width:100%;justify-content:flex-start}
</style>"""
