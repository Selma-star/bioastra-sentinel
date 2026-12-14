"""BioAstra Sentinel dashboard."""
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import streamlit as st

import ui
from bioastra.comms import CommsQueue
from bioastra.comms.earthlink import refresh, transmit
from bioastra.ingest import ingest, ingest_records
from bioastra.pipeline import INPUTS, PROFILES, analyze, delay_minutes
from bioastra.simulate import generate
from bioastra.spaceweather import KINDS, fetch

st.set_page_config(page_title="BioAstra Sentinel", page_icon=":material/satellite_alt:", layout="wide")
ss = st.session_state
ui.html(ui.CSS)
ss.setdefault("queue", CommsQueue())
ss.setdefault("manual", [])
ss.setdefault("page", "overview")
PAGES = {"overview": ("Mission overview", "dashboard"), "profile": ("Astronaut profile", "person"),
         "alerts": ("Alerts", "notifications"), "link": ("Earth-Link", "satellite_alt"),
         "weather": ("Space weather", "wb_sunny")}


def go(page):
    ss.page = page

with st.sidebar:
    ui.html('<div class="bx-title">BioAstra Sentinel</div><div class="bx-sub">Autonomous crew health monitoring</div>')
    nav = st.container()
    st.markdown("**Mission configuration**")
    mission = st.selectbox("Mission profile", list(PROFILES))
    ui.grid([ui.card("One-way light delay", f"{delay_minutes(mission):.0f}", "min")])
    source = st.radio("Data source", ["Synthetic", "Upload CSV/JSON", "Manual entry"])
    file = st.file_uploader("Telemetry", ["csv", "json"]) if source == "Upload CSV/JSON" else None

hero = st.empty()
tel = base = None
try:
    if source == "Synthetic":
        sim = generate(profile=PROFILES[mission], seed=int(st.sidebar.number_input("Seed", 0, 9999, 42)))
        tel, base = sim.telemetry, sim.baselines
    elif file:
        res = ingest(file.getvalue(), fmt=file.name.rsplit(".", 1)[-1].lower())
        tel, base = res.telemetry, res.baselines
    elif source == "Manual entry":
        with st.form("manual"):
            aid = st.text_input("Astronaut ID", "AST-01")
            sol = st.number_input("Sol", 1, 2000, 1)
            cols = st.columns(3)
            vals = {v: cols[i % 3].number_input(f"{ui.LABELS[v][0]} ({ui.LABELS[v][1]})", value=None) for i, v in enumerate(INPUTS)}
            if st.form_submit_button("Add record"):
                row = {"astronaut_id": aid, "astronaut_name": aid, "sol": int(sol), **vals}
                ingest_records(ss.manual + [row])  # validate before keeping
                ss.manual.append(row)
        if ss.manual:
            tel = ingest_records(ss.manual).telemetry
    data = analyze(tel, base, mission) if tel is not None else None
except Exception as exc:
    st.error(f"Could not process telemetry: {exc}")
    data = None

if data is not None:
    data = data.sort_values(["astronaut_id", "sol_index"])
    latest = data.groupby("astronaut_id").tail(1)
else:
    latest = None

hero.markdown(ui.hero(mission, {"Upload CSV/JSON": "Uploaded", "Manual entry": "Manual"}.get(source, source), latest,
                      f"{datetime.now(timezone.utc):%H:%M}"), unsafe_allow_html=True)
flagged = 0 if latest is None else int((latest.severity != "NOMINAL").sum())
with nav:
    for key, (label, icon) in PAGES.items():
        text = f"{label} ({flagged})" if key == "alerts" and flagged else label
        st.button(text, key=f"nav-{key}", icon=f":material/{icon}:", on_click=go, args=(key,), use_container_width=True,
                  type="primary" if ss.page == key else "secondary")
with st.sidebar:
    ui.grid([ui.card("Telemetry records loaded", 0 if data is None else len(data))])
if ss.page == "overview":
    if data is None:
        st.info("Choose a data source in the sidebar to begin.")
    else:
        ui.html(ui.kpis(data, latest))
        ui.html(ui.crew_table(data, latest))
        st.button("View astronaut details", on_click=go, args=("profile",))
        trends, notes, comms = st.columns([5, 4, 3])
        with trends, st.container(border=True):
            st.markdown("**Telemetry trends**")
            var = st.selectbox("Trend measurement", [v for v in INPUTS if v in data],
                               format_func=lambda v: ui.LABELS[v][0], label_visibility="collapsed")
            st.plotly_chart(ui.trend_chart(data, var), use_container_width=True, theme=None)
        with notes:
            ui.html(ui.insights(latest, delay_minutes(mission)))
        with comms:
            rows = refresh(ss.queue)
            sent = [m.content["sent_at"] for m in ss.queue.messages.values() if "sent_at" in m.content]
            last = f"{datetime.fromtimestamp(max(sent), timezone.utc):%H:%M:%S} UTC" if sent else "none yet"
            ui.html(ui.link_status(rows, last))
            st.button("Open Earth-Link", on_click=go, args=("link",))
        st.subheader("Alert trend")
        if (data.severity != "NOMINAL").any():
            st.plotly_chart(ui.severity_trend(data), use_container_width=True, theme=None)
        else:
            st.caption("No records have been flagged.")
        with st.expander("Crew cards"):
            ui.grid([ui.crew_card(r) for _, r in latest.iterrows()], 260)
        with st.expander("What do these statuses and terms mean?"):
            st.markdown(ui.GUIDE)
        with st.expander("Status table and explanations"):
            st.dataframe(latest[["astronaut_id", "sol_index", "severity", "possible_pattern", "explanation"]],
                         hide_index=True, use_container_width=True)
if ss.page == "profile":
    if data is None:
        st.info("No telemetry loaded.")
    else:
        if ss.get("aid_saved") in set(latest.astronaut_id):
            ss.setdefault("aid", ss.aid_saved)
        aid = st.selectbox("Astronaut", latest.astronaut_id, key="aid")
        ss.aid_saved = aid
        mine = data[data.astronaut_id == aid]
        now = mine.iloc[-1]
        ui.html(f'<div class="bx-row"><span class="bx-title">{ui.escape(str(aid))}</span>{ui.pill(now.severity)}</div>'
                f'<div class="bx-sub">Latest record: sol {int(now.sol_index)}</div>')
        ui.grid([ui.card(ui.LABELS[v][0], ui.fmt(now, v), ui.LABELS[v][1]) for v in INPUTS if v in mine], 160)
        chart_col, log_col = st.columns([3, 2])
        with chart_col:
            var = st.selectbox("Measurement", [v for v in INPUTS if v in mine], format_func=lambda v: ui.LABELS[v][0])
            st.plotly_chart(ui.style_chart(px.line(mine, x="sol_index", y=var, markers=True), var),
                            use_container_width=True, theme=None)
        with log_col:
            st.markdown("**Health history**")
            st.dataframe(mine[["sol_index", "severity", "explanation"]], hide_index=True,
                         height=470, use_container_width=True)
if ss.page == "alerts":
    if data is None:
        st.info("No telemetry loaded.")
    else:
        st.caption("Heuristic research prototype, not a medical device. Patterns are hypotheses, not diagnoses.")
        with st.expander("What do these statuses and terms mean?"):
            st.markdown(ui.GUIDE)
        active = latest[latest.severity != "NOMINAL"]
        if active.empty:
            st.success("No active alerts. All crew are nominal at their latest record.")
        for i, r in active.iterrows():
            with st.container(border=True):
                contact = "Yes" if r.contact_earth else "Not required"
                ui.html(f'<div class="bx-alert" style="--tone:{ui.TONE[r.severity]}"><div class="bx-row">'
                        f'<span class="bx-val">{ui.escape(str(r.astronaut_id))}, sol {int(r.sol_index)}</span>{ui.pill(r.severity)}</div>'
                        f'<div class="bx-sub">Possible pattern: {ui.escape(r.possible_pattern.replace("_", " "))}</div>'
                        f'<p>{ui.escape(r.explanation)}</p><p><b>Recommended action:</b> {ui.escape(r.action)}<br>'
                        f'<b>Contact Earth:</b> {contact}</p></div>')
                mid = f"{mission}-{r.astronaut_id}-{r.sol_index}"
                if mid not in ss.queue.messages and st.button("Add to Earth-Link queue", key=mid):
                    ss.queue.enqueue(mid, "critical" if r.severity == "CRITICAL" else "medium",
                                     {"astronaut_id": r.astronaut_id, "alert": r.explanation, "mission": mission})
                elif mid in ss.queue.messages:
                    st.caption("In the Earth-Link queue")


@st.fragment(run_every=1)
def queue_view():
    for mid, m in ss.queue.messages.items():
        if m.status.value == "Queued" and st.button(f"Transmit {mid}", key=f"tx-{mid}"):
            transmit(ss.queue, mid, delay_minutes(m.content["mission"]) * 60)
    rows = refresh(ss.queue)
    tones = {"Queued": "ADVISORY", "In-Transit": "info", "Acknowledged": "NOMINAL"}
    delay = delay_minutes(mission)
    ui.grid([ui.card("One-way delay", f"{delay:.0f}", "min"), ui.card("Round trip", f"{2 * delay:.0f}", "min")]
            + [ui.card(k, sum(r["status"] == k for r in rows), tone=t) for k, t in tones.items()], 150)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("Queue is empty. Add an alert from the Alerts tab.")
    st.caption("Acknowledgement is simulated after one round trip.")


if ss.page == "link":
    queue_view()
if ss.page == "weather":
    if st.button("Fetch last 30 days from NASA DONKI"):
        ss.weather = {k: fetch(k) for k in KINDS}
    results = ss.get("weather", {})
    panels = []
    for kind, label in KINDS.items():
        events, error = results.get(kind, (None, None))
        value, tone = ("Not fetched", "info") if events is None else ("Unavailable", "ADVISORY") if error else (len(events), "info")
        panels.append(ui.card(label, value, "events" if isinstance(value, int) else "", tone))
    ui.grid(panels, 220)
    for kind, (events, error) in results.items():
        st.subheader(KINDS[kind])
        if error:
            st.warning(error)
        elif not events:
            st.write("No events returned.")
        else:
            st.dataframe(pd.json_normalize(events), hide_index=True, use_container_width=True)
    st.caption("DONKI reports observed space weather, not crew dose. For an SEP event, check onboard dosimetry "
               "and follow the mission's flight rules on moving to the most shielded area.")
