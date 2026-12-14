"""Reusable Plotly chart builders for telemetry visualization.

Charts:
- Personal vital control charts (baseline band, EWMA, CUSUM, annotations)
- Mission strain heatmap (Astronaut × Sol × Physiological System)
- PCA state-space orbit plot with 95% healthy ellipse
- Sleep-debt cumulative ledger & recovery curve
- Cumulative radiation dose vs. limit with spike strip
- Earth-Mars latency swimlane

All charts use the validated reference palette (see references/palette.md)
and follow the dataviz skill's mark specs, accessibility, and interaction rules.
"""
from __future__ import annotations

from bioastra.config import radiation_reference_msv

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "plot_vital_control_chart",
    "plot_strain_heatmap",
    "plot_pca_orbit",
    "plot_sleep_debt_ledger",
    "plot_radiation_dose",
    "plot_latency_swimlane",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STRAIN_SYSTEMS = [
    ("cardiovascular", "cv_strain_score"),
    ("sleep_circadian", "sleep_strain_score"),
    ("thermoregulation", "thermo_strain_score"),
    ("radiation", "rad_strain_score"),
    ("behavioral", "behavioral_strain_score"),
]

VITAL_VARS = [
    "heart_rate_bpm",
    "body_temp_c",
    "bp_systolic_mmhg",
    "bp_diastolic_mmhg",
    "sleep_hours",
    "mood_score_1_10",
    "exercise_minutes",
]

# ---------------------------------------------------------------------------
# Design tokens — validated reference palette (dark mode as primary)
# ---------------------------------------------------------------------------
# Categorical (8 slots, CVD-safe adjacent pairs in both modes)
CAT = [
    "#338ced",  # 1 blue
    "#e76624",  # 2 orange
    "#00a888",  # 3 aqua
    "#d28e05",  # 4 yellow
    "#e24d8b",  # 5 magenta
    "#0aac23",  # 6 green
    "#9887ef",  # 7 violet
    "#eb6263",  # 8 red
]

# Sequential (blue single-hue, dark steps 250-700)
SEQ = [
    "#84b9f3",  # 250
    "#6aabf1",  # 300
    "#519ced",  # 350
    "#338ced",  # 400
    "#257de0",  # 450
    "#1757ac",  # 500
    "#0f4a96",  # 600
    "#0e3d7e",  # 700
]

# Diverging: blue <-> red with gray midpoint
DIV = ["#338ced", "#84b9f3", "#efefef", "#eb6263", "#ec4647"]

# Status palette (fixed, never themed)
STATUS_GOOD = "#0aac23"
STATUS_WARNING = "#fbb315"
STATUS_SERIOUS = "#f18a59"
STATUS_CRITICAL = "#dc3c3d"

# Chart chrome (dark mode surfaces)
SURFACE_1 = "#191919"       # chart surface
PAGE_PLANE = "#0b0b0b"      # page plane
TEXT_PRIMARY = "#efefef"    # primary ink
TEXT_SECONDARY = "#9c9c9c"  # secondary ink
GRIDLINE = "#303030"        # gridline (hairline)
BASELINE = "#474747"        # baseline / axis
BORDER = "rgba(255,255,255,0.10)"

# Light mode fallbacks (for light mode viewers)
SURFACE_1_LIGHT = "#ffffff"
PAGE_PLANE_LIGHT = "#f9f9f9"
TEXT_PRIMARY_LIGHT = "#191919"
TEXT_SECONDARY_LIGHT = "#666666"
GRIDLINE_LIGHT = "#e7e7e7"
BASELINE_LIGHT = "#c2c2c2"
BORDER_LIGHT = "rgba(11,11,11,0.10)"

# Categorical light mode
CAT_LIGHT = [
    "#257de0", "#f47230", "#00b894", "#f2a600",
    "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
]

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def _base_layout(title: str, height: int = 360, showlegend: bool = True, legend_position: str = "right") -> dict[str, Any]:
    """Base layout with mission-control styling."""
    # Legend positioning: "right" (default) or "left" (for sleep debt / pca orbit)
    if legend_position == "left":
        legend = {
            "font": {"color": TEXT_PRIMARY, "size": 10},
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": BORDER,
            "borderwidth": 1,
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        } if showlegend else None
        # Increased top margin for legend below title
        margin = {"l": 55, "r": 25, "t": 85, "b": 45}
    else:
        legend = {
            "font": {"color": TEXT_PRIMARY, "size": 10},
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": BORDER,
            "borderwidth": 1,
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        } if showlegend else None
        margin = {"l": 50, "r": 20, "t": 40, "b": 40}

    return {
        "title": {
            "text": title,
            "font": {"color": TEXT_PRIMARY, "size": 14, "family": "system-ui, -apple-system, Segoe UI, sans-serif"},
            "x": 0.01,
            "xanchor": "left",
        },
        "font": {"color": TEXT_PRIMARY, "family": "system-ui, -apple-system, Segoe UI, sans-serif"},
        "paper_bgcolor": PAGE_PLANE,
        "plot_bgcolor": SURFACE_1,
        "height": height,
        "margin": margin,
        "xaxis": {
            "title": {"font": {"color": TEXT_SECONDARY, "size": 11}},
            "tickfont": {"color": TEXT_SECONDARY, "size": 10},
            "gridcolor": GRIDLINE,
            "zerolinecolor": BASELINE,
            "linecolor": BASELINE,
            "showline": True,
            "mirror": True,
        },
        "yaxis": {
            "title": {"font": {"color": TEXT_SECONDARY, "size": 11}},
            "tickfont": {"color": TEXT_SECONDARY, "size": 10},
            "gridcolor": GRIDLINE,
            "zerolinecolor": BASELINE,
            "linecolor": BASELINE,
            "showline": True,
            "mirror": True,
        },
        "legend": legend,
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": SURFACE_1,
            "bordercolor": BORDER,
            "font": {"color": TEXT_PRIMARY, "size": 11, "family": "system-ui, -apple-system, Segoe UI, sans-serif"},
        },
        "dragmode": "zoom",
    }


def _light_mode_layout(base: dict) -> dict:
    """Return a light-mode variant of a layout dict."""
    light = base.copy()
    light["paper_bgcolor"] = PAGE_PLANE_LIGHT
    light["plot_bgcolor"] = SURFACE_1_LIGHT
    light["font"]["color"] = TEXT_PRIMARY_LIGHT
    if "title" in light:
        light["title"]["font"]["color"] = TEXT_PRIMARY_LIGHT
    for axis in ["xaxis", "yaxis"]:
        if axis in light:
            light[axis]["title"]["font"]["color"] = TEXT_SECONDARY_LIGHT
            light[axis]["tickfont"]["color"] = TEXT_SECONDARY_LIGHT
            light[axis]["gridcolor"] = GRIDLINE_LIGHT
            light[axis]["zerolinecolor"] = BASELINE_LIGHT
            light[axis]["linecolor"] = BASELINE_LIGHT
    if light.get("legend"):
        light["legend"]["font"]["color"] = TEXT_PRIMARY_LIGHT
        light["legend"]["bordercolor"] = BORDER_LIGHT
    if "hoverlabel" in light:
        light["hoverlabel"]["bgcolor"] = SURFACE_1_LIGHT
        light["hoverlabel"]["bordercolor"] = BORDER_LIGHT
        light["hoverlabel"]["font"]["color"] = TEXT_PRIMARY_LIGHT
    return light


def _band_trace(x, y_lower, y_upper, name: str, color: str, opacity: float = 0.15) -> dict:
    """Create a filled band trace (upper + lower with fill='tonexty')."""
    return [
        {
            "x": x,
            "y": y_upper,
            "mode": "lines",
            "name": f"{name} Upper",
            "type": "scatter",
            "line": {"width": 0},
            "showlegend": False,
            "hoverinfo": "skip",
        },
        {
            "x": x,
            "y": y_lower,
            "mode": "lines",
            "name": name,
            "type": "scatter",
            "line": {"width": 0},
            "fill": "tonexty",
            "fillcolor": color.replace(")", f", {opacity})").replace("rgb", "rgba") if "rgb" in color else f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},{opacity})",
            "showlegend": True,
            "legendgroup": name,
        },
    ]


def _line_trace(x, y, name: str, color: str, width: float = 2, dash: str | None = None, marker: dict | None = None) -> dict:
    """Create a styled line trace."""
    trace = {
        "x": x,
        "y": y,
        "mode": "lines" + ("+markers" if marker else ""),
        "name": name,
        "type": "scatter",
        "line": {"color": color, "width": width, "dash": dash} if dash else {"color": color, "width": width},
        "showlegend": True,
    }
    if marker:
        trace["marker"] = marker
    return trace


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def plot_vital_control_chart(
    telemetry: pd.DataFrame,
    vital: str,
    astronaut_id: str,
    ewma_lambda: float = 0.2,
    cusum_h: float = 3.0,
) -> dict[str, Any]:
    """
    Plot personal vital control chart with baseline band, EWMA trace, CUSUM alarms, and event annotations.

    Returns a Plotly figure specification dict.
    """
    # Filter for astronaut
    astro_mask = telemetry["astronaut_id"] == astronaut_id
    df = telemetry[astro_mask].copy().sort_values("sol_index")

    sols = df["sol_index"].values
    values = df[vital].values

    # Personal baseline from first 3 sols (run-in)
    runin_vals = df[vital].iloc[:min(3, len(df))].dropna()
    baseline = float(runin_vals.median()) if len(runin_vals) > 0 else 0.0
    mad = float(np.median(np.abs(runin_vals - baseline))) if len(runin_vals) > 0 else 1.0
    scale = mad / 0.6745 if mad > 0 else 1.0

    # Control limits (2σ ≈ 95%)
    ucl = baseline + 2 * scale
    lcl = baseline - 2 * scale

    # EWMA
    ewma_z = []
    s = 0.0
    for v in values:
        if pd.isna(v):
            ewma_z.append(np.nan)
        else:
            z = (v - baseline) / scale
            s = ewma_lambda * z + (1 - ewma_lambda) * s
            ewma_z.append(s)
    ewma_vals = [ewma_z[i] * scale + baseline if not np.isnan(ewma_z[i]) else None for i in range(len(sols))]

    # CUSUM
    cusum_pos = []
    cusum_neg = []
    c_p, c_m = 0.0, 0.0
    k = 0.5
    for v in values:
        if pd.isna(v):
            cusum_pos.append(0.0)
            cusum_neg.append(0.0)
        else:
            z = (v - baseline) / scale
            c_p = max(0.0, c_p + z - k)
            c_m = max(0.0, c_m - z - k)
            cusum_pos.append(c_p)
            cusum_neg.append(c_m)

    cusum_alarms = [i for i, (p, n) in enumerate(zip(cusum_pos, cusum_neg)) if p > cusum_h or n > cusum_h]

    # Build traces
    traces = []

    # 1. Baseline band (2σ)
    traces.extend(_band_trace(
        sols, [lcl] * len(sols), [ucl] * len(sols),
        "Baseline ±2σ", CAT[2], opacity=0.12  # aqua
    ))

    # 2. Baseline center line
    traces.append(_line_trace(sols, [baseline] * len(sols), "Baseline", CAT[2], width=1.5, dash="dot"))

    # 3. Raw vital values
    traces.append({
        "x": sols,
        "y": values,
        "mode": "lines+markers",
        "name": vital.replace("_", " ").title(),
        "type": "scatter",
        "line": {"color": CAT[0], "width": 2},  # blue
        "marker": {"color": CAT[0], "size": 5, "symbol": "circle"},
        "showlegend": True,
    })

    # 4. EWMA trace
    traces.append(_line_trace(sols, ewma_vals, "EWMA (λ=0.2)", CAT[5], width=2.5))  # green

    # 5. CUSUM alarms
    if cusum_alarms:
        traces.append({
            "x": [sols[i] for i in cusum_alarms],
            "y": [values[i] for i in cusum_alarms],
            "mode": "markers",
            "name": f"CUSUM Alarm (h={cusum_h})",
            "type": "scatter",
            "marker": {"symbol": "x", "size": 10, "color": STATUS_CRITICAL, "line": {"width": 1, "color": TEXT_PRIMARY}},
            "showlegend": True,
        })

    layout = _base_layout(f"{vital.replace('_', ' ').title()} Control Chart — {astronaut_id}")
    layout["xaxis"]["title"]["text"] = "Sol Index"
    layout["yaxis"]["title"]["text"] = vital.replace("_", " ").title()

    return {"data": traces, "layout": layout}


def _compute_strain_scores(telemetry: pd.DataFrame) -> pd.DataFrame:
    """
    Compute physiological system strain scores from telemetry vital signs.

    Returns a DataFrame with strain score columns added.
    """
    df = telemetry.copy()
    df["sol_index"] = pd.to_numeric(df["sol_index"], errors="coerce")
    df = df.sort_values(["astronaut_id", "sol_index"])

    # Per-astronaut baselines (first 3 sols as run-in)
    reference = radiation_reference_msv()
    for aid in df["astronaut_id"].unique():
        mask = df["astronaut_id"] == aid
        runin = df[mask].iloc[:3]

        if len(runin) == 0:
            continue

        # Cardiovascular strain: HR + BP deviation from baseline
        hr_bl = runin["heart_rate_bpm"].median() if "heart_rate_bpm" in runin.columns else 65
        sbp_bl = runin["bp_systolic_mmhg"].median() if "bp_systolic_mmhg" in runin.columns else 120
        dbp_bl = runin["bp_diastolic_mmhg"].median() if "bp_diastolic_mmhg" in runin.columns else 80

        # Sleep/circadian strain: sleep debt
        sleep_bl = runin["sleep_hours"].median() if "sleep_hours" in runin.columns else 7.5

        # Thermoregulation strain: temperature deviation
        temp_bl = runin["body_temp_c"].median() if "body_temp_c" in runin.columns else 36.7

        # Radiation strain: cumulative dose
        rad_bl = 0.0

        # Behavioral strain: mood + exercise deviation
        mood_bl = runin["mood_score_1_10"].median() if "mood_score_1_10" in runin.columns else 8
        ex_bl = runin["exercise_minutes"].median() if "exercise_minutes" in runin.columns else 120

        for idx in df[mask].index:
            # Cardiovascular: normalized HR + BP deviation
            cv_strain = 0
            if "heart_rate_bpm" in df.columns and pd.notna(df.loc[idx, "heart_rate_bpm"]):
                cv_strain += (df.loc[idx, "heart_rate_bpm"] - hr_bl) / max(5.0, hr_bl * 0.1)
            if "bp_systolic_mmhg" in df.columns and pd.notna(df.loc[idx, "bp_systolic_mmhg"]):
                cv_strain += (df.loc[idx, "bp_systolic_mmhg"] - sbp_bl) / max(10.0, sbp_bl * 0.1)
            if "bp_diastolic_mmhg" in df.columns and pd.notna(df.loc[idx, "bp_diastolic_mmhg"]):
                cv_strain += (df.loc[idx, "bp_diastolic_mmhg"] - dbp_bl) / max(8.0, dbp_bl * 0.1)
            df.loc[idx, "cv_strain_score"] = cv_strain / 3.0

            # Sleep/circadian: sleep debt
            if "sleep_hours" in df.columns and pd.notna(df.loc[idx, "sleep_hours"]):
                df.loc[idx, "sleep_strain_score"] = max(0, (sleep_bl - df.loc[idx, "sleep_hours"]) / sleep_bl)
            else:
                df.loc[idx, "sleep_strain_score"] = 0

            # Thermoregulation: temperature deviation
            if "body_temp_c" in df.columns and pd.notna(df.loc[idx, "body_temp_c"]):
                df.loc[idx, "thermo_strain_score"] = (df.loc[idx, "body_temp_c"] - temp_bl) / 0.5
            else:
                df.loc[idx, "thermo_strain_score"] = 0

            # Radiation: normalized cumulative dose
            if "cumulative_radiation_msv" in df.columns and pd.notna(df.loc[idx, "cumulative_radiation_msv"]):
                df.loc[idx, "rad_strain_score"] = df.loc[idx, "cumulative_radiation_msv"] / reference  # modelling reference
            else:
                df.loc[idx, "rad_strain_score"] = 0

            # Behavioral: mood + exercise deviation
            beh_strain = 0
            if "mood_score_1_10" in df.columns and pd.notna(df.loc[idx, "mood_score_1_10"]):
                beh_strain += (mood_bl - df.loc[idx, "mood_score_1_10"]) / 5.0
            if "exercise_minutes" in df.columns and pd.notna(df.loc[idx, "exercise_minutes"]):
                beh_strain += (ex_bl - df.loc[idx, "exercise_minutes"]) / 60.0
            df.loc[idx, "behavioral_strain_score"] = beh_strain / 2.0

    return df


def plot_strain_heatmap(
    telemetry: pd.DataFrame,
    systems: list[str] | None = None,
) -> dict[str, Any]:
    """
    Plot mission strain heatmap (Astronaut × Sol × Physiological System).

    Uses diverging palette (blue <-> red) with gray midpoint at 0.
    """
    # Compute strain scores if not present
    strain_cols_exist = any(f"{sys}_strain_score" in telemetry.columns for sys, _ in STRAIN_SYSTEMS)
    if not strain_cols_exist:
        telemetry = _compute_strain_scores(telemetry)

    if systems:
        sys_to_col = dict(STRAIN_SYSTEMS)
        strain_cols = [sys_to_col[s] for s in systems if s in sys_to_col]
    else:
        strain_cols = [col for _, col in STRAIN_SYSTEMS]

    # Get unique astronauts and sols
    astronauts = sorted(telemetry["astronaut_id"].unique())
    sols = sorted(telemetry["sol_index"].dropna().unique())

    if not astronauts or not sols:
        return {"data": [], "layout": _base_layout("Mission Strain Heatmap", showlegend=False)}

    # Build long-form data
    rows = []
    for col in strain_cols:
        if col not in telemetry.columns:
            continue
        system_name = col.replace("_strain_score", "").replace("_", " ").title()
        for aid in astronauts:
            aid_data = telemetry[telemetry["astronaut_id"] == aid]
            for sol in sols:
                sol_row = aid_data[aid_data["sol_index"] == sol]
                if len(sol_row) > 0:
                    rows.append({
                        "astronaut": aid,
                        "system": system_name,
                        "sol": sol,
                        "value": float(sol_row[col].iloc[0]),
                    })

    if not rows:
        return {"data": [], "layout": _base_layout("Mission Strain Heatmap", showlegend=False)}

    df_hm = pd.DataFrame(rows)

    # Pivot to matrix: (astronaut-system) × sol
    pivot = df_hm.pivot_table(
        index=["astronaut", "system"],
        columns="sol",
        values="value",
        aggfunc="first",
    )
    pivot = pivot.reindex(index=sorted(pivot.index), columns=sorted(pivot.columns))

    y_labels = [f"{a} — {s}" for a, s in pivot.index]

    trace = {
        "z": pivot.values,
        "x": pivot.columns.tolist(),
        "y": y_labels,
        "type": "heatmap",
        "colorscale": [
            [0.0, CAT[0]],      # blue (negative strain)
            [0.5, "#efefef"],   # gray midpoint
            [1.0, CAT[7]],      # red (positive strain)
        ],
        "zmid": 0,
        "colorbar": {
            "title": {"text": "Strain Score", "font": {"color": TEXT_SECONDARY, "size": 10}},
            "tickfont": {"color": TEXT_SECONDARY, "size": 9},
            "len": 0.8,
            "thickness": 12,
            "outlinecolor": BORDER,
        },
        "hoverongaps": False,
        "hoverinfo": "x+y+z",
        "hovertemplate": "Astronaut-System: %{y}<br>Sol: %{x}<br>Strain: %{z:.2f}<extra></extra>",
    }

    layout = _base_layout("Mission Strain Heatmap (Astronaut × Sol × System)", height=420, showlegend=False)
    layout["xaxis"]["title"]["text"] = "Sol"
    layout["yaxis"]["title"]["text"] = "Astronaut — System"
    layout["yaxis"]["autorange"] = "reversed"  # Top = first astronaut
    layout["margin"]["l"] = 140  # Room for y-axis labels

    return {"data": [trace], "layout": layout}


def plot_pca_orbit(
    telemetry: pd.DataFrame,
    n_components: int = 3,
    healthy_window: int = 14,
) -> dict[str, Any]:
    """
    Plot PCA state-space orbit with 95% healthy baseline ellipse.

    Shows crew trajectories in reduced-dimension space.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    available_cols = [c for c in VITAL_VARS if c in telemetry.columns]
    if len(available_cols) < 2:
        return {"data": [], "layout": _base_layout("PCA State-Space Orbit (Insufficient Data)")}

    df = telemetry.copy()
    df["sol_index"] = pd.to_numeric(df["sol_index"], errors="coerce")
    df = df.sort_values(["astronaut_id", "sol_index"])

    # Fill missing per astronaut
    for col in available_cols:
        df[col] = df.groupby("astronaut_id")[col].transform(
            lambda x: x.ffill().bfill()
        )

    # PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[available_cols].dropna().values)

    pca = PCA(n_components=n_components)
    components = pca.fit_transform(X_scaled)

    df_clean = df.dropna(subset=available_cols).copy()
    df_clean["pc1"] = components[:, 0]
    df_clean["pc2"] = components[:, 1]
    if n_components >= 3:
        df_clean["pc3"] = components[:, 2]

    # Healthy vs event split
    healthy_mask = df_clean["sol_index"] <= healthy_window
    astronauts = sorted(df_clean["astronaut_id"].unique())

    traces = []

    # 1. Healthy baseline points (all astronauts)
    traces.append({
        "x": df_clean.loc[healthy_mask, "pc1"].tolist(),
        "y": df_clean.loc[healthy_mask, "pc2"].tolist(),
        "mode": "markers",
        "name": f"Healthy Baseline (sols 1–{healthy_window})",
        "type": "scatter",
        "marker": {"color": STATUS_GOOD, "opacity": 0.4, "size": 6, "symbol": "circle"},
        "text": df_clean.loc[healthy_mask, "sol_index"].astype(str).tolist(),
        "hovertemplate": "PC1: %{x:.2f}<br>PC2: %{y:.2f}<br>Sol: %{text}<extra></extra>",
        "showlegend": True,
    })

    # 2. Event/out-of-baseline points
    traces.append({
        "x": df_clean.loc[~healthy_mask, "pc1"].tolist(),
        "y": df_clean.loc[~healthy_mask, "pc2"].tolist(),
        "mode": "markers",
        "name": f"Event / OOB (sol > {healthy_window})",
        "type": "scatter",
        "marker": {"color": STATUS_CRITICAL, "opacity": 0.7, "size": 8, "symbol": "diamond"},
        "text": df_clean.loc[~healthy_mask, "sol_index"].astype(str).tolist(),
        "hovertemplate": "PC1: %{x:.2f}<br>PC2: %{y:.2f}<br>Sol: %{text}<extra></extra>",
        "showlegend": True,
    })

    # 3. Per-astronaut trajectory lines (connect sol sequence)
    # Track which astronaut is "selected" (last one rendered becomes the focus)
    for i, aid in enumerate(astronauts):
        aid_df = df_clean[df_clean["astronaut_id"] == aid].sort_values("sol_index")
        if len(aid_df) < 2:
            continue
        color = CAT[i % len(CAT)]
        # Highlight the last astronaut (selected) with thicker line; dim others
        is_selected = (i == len(astronauts) - 1)
        traces.append({
            "x": aid_df["pc1"].tolist(),
            "y": aid_df["pc2"].tolist(),
            "mode": "lines",
            "name": f"{aid} trajectory",
            "type": "scatter",
            "line": {"color": color, "width": 3.5 if is_selected else 1.5, "dash": "solid"},
            "showlegend": False,
            "legendgroup": aid,
            "opacity": 0.25 if not is_selected else 1.0,
            "hoverinfo": "skip",
        })

    # 4. 95% confidence ellipse for healthy baseline
    pc1_h = df_clean.loc[healthy_mask, "pc1"]
    pc2_h = df_clean.loc[healthy_mask, "pc2"]
    if len(pc1_h) > 2:
        center = (np.mean(pc1_h), np.mean(pc2_h))
        cov = np.cov(pc1_h, pc2_h)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
        chi2_val = stats.chi2.ppf(0.95, 2)
        width = np.sqrt(eigenvalues[0] * chi2_val)
        height = np.sqrt(eigenvalues[1] * chi2_val)

        theta = np.linspace(0, 2 * np.pi, 100)
        ellipse_x = center[0] + width * np.cos(theta) * np.cos(np.radians(angle)) - height * np.sin(theta) * np.sin(np.radians(angle))
        ellipse_y = center[1] + width * np.cos(theta) * np.sin(np.radians(angle)) + height * np.sin(theta) * np.cos(np.radians(angle))

        traces.append({
            "x": ellipse_x.tolist(),
            "y": ellipse_y.tolist(),
            "mode": "lines",
            "name": "95% Healthy Ellipse",
            "type": "scatter",
            "line": {"dash": "dash", "color": STATUS_GOOD, "width": 2},
            "fillcolor": f"rgba({int(STATUS_GOOD[1:3],16)},{int(STATUS_GOOD[3:5],16)},{int(STATUS_GOOD[5:7],16)},0.1)",
            "showlegend": True,
            "hoverinfo": "skip",
        })

    layout = _base_layout("PCA State-Space Orbit (95% Healthy Ellipse)", height=420, legend_position="left")
    layout["xaxis"]["title"]["text"] = f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)"
    layout["yaxis"]["title"]["text"] = f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)"

    # 3D version using plotly.graph_objects
    if n_components == 3:
        import plotly.graph_objects as go
        fig = go.Figure()
        for tr in traces:
            if "z" in tr:
                fig.add_trace(go.Scatter3d(**tr))
            else:
                tr_3d = tr.copy()
                tr_3d["z"] = [0] * len(tr_3d["x"])
                fig.add_trace(go.Scatter3d(**tr_3d))
        fig.update_layout(
            scene=dict(
                xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
                zaxis_title=f"PC3 ({pca.explained_variance_ratio_[2]:.1%})",
                xaxis=dict(gridcolor=GRIDLINE, zerolinecolor=BASELINE),
                yaxis=dict(gridcolor=GRIDLINE, zerolinecolor=BASELINE),
                zaxis=dict(gridcolor=GRIDLINE, zerolinecolor=BASELINE),
            ),
            paper_bgcolor=PAGE_PLANE,
            plot_bgcolor=SURFACE_1,
            font=dict(color=TEXT_PRIMARY, family="system-ui, -apple-system, Segoe UI, sans-serif"),
            title=dict(text="PCA State-Space Orbit (3D)", font=dict(color=TEXT_PRIMARY, size=14), x=0.01),
            margin=dict(l=0, r=0, t=85, b=45),
            legend=dict(font=dict(color=TEXT_PRIMARY, size=10), orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            hovermode="closest",
        )
        return fig.to_dict()

    return {"data": traces, "layout": layout}


def plot_sleep_debt_ledger(
    telemetry: pd.DataFrame,
) -> dict[str, Any]:
    """
    Plot sleep-debt cumulative ledger & recovery curve.

    Shows cumulative sleep debt over time per astronaut.
    """
    df = telemetry.copy()
    df["sol_index"] = pd.to_numeric(df["sol_index"], errors="coerce")
    df = df.sort_values(["astronaut_id", "sol_index"])

    astronauts = sorted(df["astronaut_id"].unique())
    traces = []

    for i, aid in enumerate(astronauts):
        aid_df = df[df["astronaut_id"] == aid].sort_values("sol_index")
        nominal = aid_df["sleep_hours"].median()
        debt = np.maximum(0, nominal - aid_df["sleep_hours"])
        cumulative = debt.cumsum()

        color = CAT[i % len(CAT)]

        traces.append({
            "x": aid_df["sol_index"].tolist(),
            "y": cumulative.tolist(),
            "mode": "lines",
            "name": f"{aid} Cumulative Debt",
            "type": "scatter",
            "line": {"color": color, "width": 2.5},
            "fill": "tozeroy",
            "fillcolor": f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.12)",
            "showlegend": True,
            "hovertemplate": f"{aid}<br>Sol: %{{x}}<br>Cumulative Debt: %{{y:.1f}} h<extra></extra>",
        })

    layout = _base_layout("Sleep Debt Ledger & Recovery", height=360, legend_position="left")
    layout["xaxis"]["title"]["text"] = "Sol Index"
    layout["yaxis"]["title"]["text"] = "Cumulative Sleep Debt (hours)"

    return {"data": traces, "layout": layout}


def plot_radiation_dose(
    telemetry: pd.DataFrame,
    reference_msv: float | None = None,
) -> dict[str, Any]:
    """
    Plot cumulative radiation dose vs. a modelling reference (not a career limit) with daily spike markers.

    Uses sequential blue for cumulative, orange for daily spikes.
    """
    if reference_msv is None:
        reference_msv = radiation_reference_msv()
    df = telemetry.copy()
    df["sol_index"] = pd.to_numeric(df["sol_index"], errors="coerce")
    df = df.sort_values(["astronaut_id", "sol_index"])

    astronauts = sorted(df["astronaut_id"].unique())
    traces = []

    for i, aid in enumerate(astronauts):
        aid_df = df[df["astronaut_id"] == aid].sort_values("sol_index")
        color = CAT[i % len(CAT)]

        # Cumulative dose line
        traces.append({
            "x": aid_df["sol_index"].tolist(),
            "y": aid_df["cumulative_radiation_msv"].tolist(),
            "mode": "lines+markers",
            "name": f"{aid} Cumulative Dose",
            "type": "scatter",
            "line": {"color": color, "width": 2.5},
            "marker": {"color": color, "size": 5},
            "showlegend": True,
            "hovertemplate": f"{aid}<br>Sol: %{{x}}<br>Cumulative: %{{y:.2f}} mSv<extra></extra>",
        })

        # Daily dose spikes (secondary y-axis)
        if "daily_radiation_msv" in aid_df.columns:
            traces.append({
                "x": aid_df["sol_index"].tolist(),
                "y": aid_df["daily_radiation_msv"].tolist(),
                "mode": "markers",
                "name": f"{aid} Daily Dose",
                "type": "scatter",
                "marker": {"color": CAT[1], "size": 7, "symbol": "star", "line": {"width": 0.5, "color": TEXT_PRIMARY}},
                "yaxis": "y2",
                "showlegend": False,
                "legendgroup": aid,
                "hovertemplate": f"{aid}<br>Sol: %{{x}}<br>Daily: %{{y:.3f}} mSv<extra></extra>",
            })

    # Modelling reference line
    min_sol = df["sol_index"].min()
    max_sol = df["sol_index"].max()
    traces.append({
        "x": [min_sol, max_sol],
        "y": [reference_msv, reference_msv],
        "mode": "lines",
        "name": f"Modelling reference ({reference_msv:g} mSv)",
        "type": "scatter",
        "line": {"dash": "dash", "color": STATUS_CRITICAL, "width": 2},
        "showlegend": True,
        "hoverinfo": "skip",
    })

    layout = _base_layout("Cumulative Radiation Dose vs. Modelling Reference", height=360, legend_position="right")
    layout["xaxis"]["title"]["text"] = "Sol Index"
    layout["yaxis"]["title"]["text"] = "Cumulative Dose (mSv)"
    layout["yaxis2"] = {
        "title": {"text": "Daily Dose (mSv)", "font": {"color": CAT[1], "size": 11}},
        "overlaying": "y",
        "side": "right",
        "tickfont": {"color": CAT[1], "size": 10},
        "gridcolor": "rgba(0,0,0,0)",
        "zerolinecolor": BASELINE,
        "showline": False,
    }

    return {"data": traces, "layout": layout}


def plot_latency_swimlane(
    telemetry: pd.DataFrame,
    detection_results: dict[str, Any] | None = None,
    one_way_light_delay_min: float = 180.0,
) -> dict[str, Any]:
    """
    Plot Earth-Mars latency swimlane comparing onboard autonomous detection vs. ground response.

    Shows time from event onset to detection/response, accounting for round-trip delay.
    """
    # Event timeline (simulated representative events)
    events = [
        {"name": "Solar Particle Event", "onset": 11, "onboard_det": 11, "ground_det": 15, "response": 17},
        {"name": "Febrile Episode", "onset": 7, "onboard_det": 7, "ground_det": 11, "response": 13},
        {"name": "Sleep Debt Cascade", "onset": 10, "onboard_det": 12, "ground_det": 14, "response": 16},
    ]

    sols_to_min = lambda s: s * 24 * 60
    delay_min = one_way_light_delay_min

    traces = []
    y_positions = [3, 2, 1]  # Top to bottom

    for i, ev in enumerate(events):
        y = y_positions[i]
        onset_min = sols_to_min(ev["onset"])
        onboard_min = sols_to_min(ev["onboard_det"])
        ground_min = sols_to_min(ev["ground_det"])
        response_min = sols_to_min(ev["response"])

        # Onboard detection bar (green, immediate)
        traces.append({
            "x": [onset_min, onboard_min],
            "y": [y, y],
            "type": "bar",
            "orientation": "h",
            "name": "Onboard Detection",
            "marker": {"color": STATUS_GOOD, "line": {"width": 0}},
            "width": 0.6,
            "showlegend": i == 0,
            "legendgroup": "onboard",
            "hoverinfo": "skip",
            "base": onset_min,
        })

        # Ground response bar (orange, delayed by round-trip)
        traces.append({
            "x": [ground_min, response_min],
            "y": [y, y],
            "type": "bar",
            "orientation": "h",
            "name": "Ground Response (round-trip delay)",
            "marker": {"color": CAT[1], "line": {"width": 0}},  # orange
            "width": 0.6,
            "showlegend": i == 0,
            "legendgroup": "ground",
            "hoverinfo": "skip",
            "base": ground_min,
        })

        # Event onset marker
        onset_h = onset_min / 60
        traces.append({
            "x": [onset_min],
            "y": [y],
            "mode": "markers+text",
            "text": [f"Event @ {onset_h:.0f}h"],
            "textposition": "top center",
            "textfont": {"color": TEXT_SECONDARY, "size": 9},
            "type": "scatter",
            "marker": {"color": TEXT_PRIMARY, "size": 10, "symbol": "circle", "line": {"width": 1.5, "color": TEXT_PRIMARY}},
            "showlegend": False,
            "hoverinfo": "text",
            "hovertext": [f"{ev['name']} onset: sol {ev['onset']} ({onset_h:.0f}h)"],
        })

        # Light delay annotation (only first event to avoid clutter)
        if i == 0 and delay_min > 0:
            traces.append({
                "x": [onset_min + delay_min],
                "y": [y + 0.35],
                "mode": "text",
                "text": [f"⟳ +{delay_min:.0f} min one-way light delay"],
                "textfont": {"color": CAT[1], "size": 9},
                "type": "scatter",
                "showlegend": False,
                "hoverinfo": "skip",
            })

    layout = _base_layout(
        f"Earth–Mars Latency Swimlane (One-way delay: {delay_min:.0f} min)",
        height=280,
    )
    layout["xaxis"]["title"]["text"] = "Mission Time (hours)"
    layout["xaxis"]["tickformat"] = ".0f"
    layout["xaxis"]["tickvals"] = [i * 24 * 60 for i in range(0, 21, 2)]
    layout["xaxis"]["ticktext"] = [f"{i*24}" for i in range(0, 21, 2)]
    layout["yaxis"]["title"]["text"] = ""
    layout["yaxis"]["ticktext"] = [ev["name"] for ev in events]
    layout["yaxis"]["tickvals"] = [1, 2, 3]
    layout["yaxis"]["autorange"] = "reversed"
    layout["yaxis"]["range"] = [0.5, 3.5]
    layout["bargap"] = 0.3
    layout["barmode"] = "overlay"

    return {"data": traces, "layout": layout}