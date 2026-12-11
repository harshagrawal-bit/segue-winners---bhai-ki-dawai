"""
TrialSense — shared visual helpers for the Streamlit app.

Kept out of app.py so the UI file stays readable: this module owns molecule
rendering, the charts, and the small HTML components (styled by assets/style.css).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import plotly.graph_objects as go
from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D

from . import palette
from .palette import ACCENT, HIGH, INK, LOW, MODERATE, MUTED, NEUTRAL, SEVERE

RDLogger.DisableLog("rdApp.*")

# --- Palette (values in palette.py) -----------------------------------------
PANEL = palette.SURFACE
PANEL_EDGE = palette.LINE

RISK_COLORS = {
    "Low": LOW,
    "None": LOW,
    "Info": NEUTRAL,
    "Mild": MODERATE,
    "Moderate": MODERATE,
    "Medium": MODERATE,
    "High": HIGH,
    "Severe": SEVERE,
    "Critical": SEVERE,
}


def stylesheet() -> str:
    """The app's CSS, with palette.py exposed to it as custom properties."""
    names = ("INK", "MUTED", "SURFACE", "WASH", "LINE", "ACCENT")
    tokens = "".join(f"--ts-{n.lower()}:{getattr(palette, n)};" for n in names)
    css = (Path(__file__).parent.parent / "assets" / "style.css").read_text(encoding="utf-8")
    return f"<style>:root{{{tokens}}}\n{css}</style>"


def molecule_svg(smiles: str, width: int = 330, height: int = 210) -> str:
    """
    Render a molecule as a transparent SVG for a white page.

    Showing the actual structure matters for the pitch: it makes visible that
    the tool reads chemistry, not just a drug name in a lookup table.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return f"<div style='color:{MUTED};padding:1rem'>Structure unavailable</div>"

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 2
    opts.updateAtomPalette(
        {
            0: (0.086, 0.141, 0.122),  # ink, for anything unlisted
            6: (0.086, 0.141, 0.122),  # C — set explicitly so bonds match text
            7: (0.10, 0.36, 0.60),  # N
            8: (0.66, 0.16, 0.20),  # O
            9: (0.12, 0.45, 0.32),  # F
            15: (0.70, 0.36, 0.12),  # P
            16: (0.58, 0.42, 0.04),  # S
            17: (0.12, 0.45, 0.32),  # Cl
            35: (0.50, 0.26, 0.12),  # Br
            53: (0.38, 0.22, 0.52),  # I
        }
    )
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def risk_scale(score: float, band: str, color: str) -> str:
    """
    Composite 0-100 risk: the number, its band, and where it sits on the scale.

    A ruler rather than a dial. The four bands are the same width the report
    uses to name them (0-25-50-75-100), so the marker's position and the word
    beside the number always tell the same story.
    """
    steps = (("Low", LOW), ("Moderate", MODERATE), ("High", HIGH), ("Critical", SEVERE))
    cells = "".join(
        f"<i style='background:{c};opacity:{1 if name == band else .22}'></i>"
        for name, c in steps
    )
    pos = max(0.0, min(100.0, score))
    return (
        f"<div class='ts-score' role='img' aria-label='Composite risk {score:.0f} of 100, {band}'>"
        f"<div class='ts-score-num'><b>{score:.0f}</b><span>/ 100</span>"
        f"<em>{dot(color)}{band} risk</em></div>"
        f"<div class='ts-score-bar'>{cells}<u style='left:{pos:.1f}%'></u></div></div>"
    )


def exposure_chart(exposures) -> go.Figure:
    """
    Exposure change vs a healthy adult, as diverging bars centred on 1.0.

    The bars plot log2(ratio), so they grow rightwards from the 1.0 baseline for
    accumulation and leftwards for faster clearance, and a 2x rise is the same
    visual distance as a 2x fall. Tick labels are relabelled back to plain
    multipliers so nobody has to read a logarithm.

    An earlier version put the raw ratio on a log-scaled axis. That was
    misleading: Plotly grows bars from the axis floor, not from 1.0, so a
    harmless 1.04x change rendered as a bar spanning most of the panel.
    """
    names = [e.drug_name for e in exposures]
    ratios = [e.exposure_ratio for e in exposures]
    logs = [math.log2(max(1e-6, r)) for r in ratios]
    colors = [
        RISK_COLORS["Severe"] if r >= 2.0
        else RISK_COLORS["High"] if r >= 1.5
        else RISK_COLORS["Moderate"] if r >= 1.2
        else RISK_COLORS["Low"]
        for r in ratios
    ]
    fig = go.Figure(
        go.Bar(
            x=logs,
            y=names,
            orientation="h",
            marker=dict(color=colors, cornerradius=3),
            width=0.34,
            text=[f"  {r:.2f}×  " for r in ratios],
            textposition="outside",
            textfont={"color": INK, "size": 14},
            customdata=ratios,
            hovertemplate="%{y}: %{customdata:.2f}× normal exposure<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color=MUTED)

    # Symmetric range so the 1.0 baseline sits visually in a sensible place.
    span = max(1.0, max(abs(v) for v in logs) * 1.5) if logs else 1.0
    ticks = [t for t in (-2, -1, 0, 1, 2, 3) if abs(t) <= span + 0.5]
    fig.update_layout(
        height=130 + 54 * len(names),
        margin=dict(l=8, r=34, t=34, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": INK},
        xaxis=dict(
            title=dict(
                text="Exposure relative to a healthy adult (1× = unchanged)",
                font={"color": MUTED, "size": 12},
            ),
            range=[-span, span],
            tickmode="array",
            tickvals=ticks,
            ticktext=[f"{2.0**t:g}×" for t in ticks],
            gridcolor=PANEL_EDGE,
            zeroline=False,
        ),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        showlegend=False,
    )
    return fig


def resistance_chart(probabilities: dict[str, float], last_resort: set[str]) -> go.Figure:
    """Per-antibiotic-class resistance probability, ordered most-resistant first."""
    items = sorted(probabilities.items(), key=lambda kv: kv[1])
    classes = [k for k, _ in items]
    values = [v * 100 for _, v in items]
    colors = [
        (RISK_COLORS["Critical"] if c in last_resort else RISK_COLORS["High"])
        if v >= 50
        else (RISK_COLORS["Moderate"] if v >= 25 else RISK_COLORS["Low"])
        for c, v in zip(classes, values)
    ]
    labels = [f"{c} ★" if c in last_resort else c for c in classes]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, cornerradius=3),
            width=0.6,
            text=[f"{v:.0f}%" for v in values],
            textposition="outside",
            textfont={"color": INK, "size": 12},
            hovertemplate="%{y}: %{x:.0f}% predicted resistance<extra></extra>",
        )
    )
    fig.add_vline(x=50, line_dash="dash", line_color=MUTED, line_width=1.5, layer="below")
    fig.update_layout(
        height=460,
        margin=dict(l=8, r=44, t=16, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": INK},
        xaxis=dict(
            title=dict(
                text="Predicted resistance probability (★ = last-resort class)",
                font={"color": MUTED, "size": 12},
            ),
            range=[0, 112],
            gridcolor=PANEL_EDGE,
        ),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        showlegend=False,
    )
    return fig


def screening_probability_chart(prob: float, threshold: float) -> go.Figure:
    """
    The structure-only filter's single probability, against its decision
    threshold. A one-bar chart rather than a gauge, so the threshold line —
    the part that actually determines the flag — is unmissable.
    """
    color = RISK_COLORS["Severe"] if prob >= threshold else RISK_COLORS["Low"]
    fig = go.Figure(
        go.Bar(
            x=[prob * 100],
            y=["structure-only<br>screening filter"],
            orientation="h",
            marker=dict(color=color, cornerradius=3),
            width=0.4,
            text=[f"{prob*100:.0f}%"],
            textposition="outside",
            textfont={"color": INK, "size": 15},
            hovertemplate="%{x:.0f}% probability of a clinically significant interaction<extra></extra>",
        )
    )
    fig.add_vline(
        x=threshold * 100,
        line_dash="dash",
        line_color=INK,
        annotation_text=f"flag threshold {threshold:.0%}",
        annotation_font_color=MUTED,
        annotation_font_size=11,
        annotation_position="top",
    )
    fig.update_layout(
        height=150,
        margin=dict(l=8, r=44, t=34, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": INK},
        xaxis=dict(
            title=dict(
                text="Probability this pairing is clinically significant",
                font={"color": MUTED, "size": 12},
            ),
            range=[0, 112],
            gridcolor=PANEL_EDGE,
        ),
        yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont={"size": 11}),
        showlegend=False,
    )
    return fig


# --- Small HTML components ---------------------------------------------------


def md_bold(text: str) -> str:
    """
    Convert `**bold**` to `<b>bold</b>`.

    The report's action strings are written in Markdown, but they are rendered
    inside raw HTML blocks where Streamlit's Markdown parser never runs —
    without this the user sees literal asterisks.
    """
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


# Colours that carry no risk meaning, so they never earn a dot.
_SILENT = {INK, MUTED, ACCENT, NEUTRAL}


def dot(color: str) -> str:
    """The one risk mark used everywhere: a small filled circle."""
    if color in _SILENT:
        return ""
    return f"<i class='ts-dot' style='background:{color}'></i>"


def card(title: str, body: str, color: str = ACCENT, tag: str = "") -> str:
    """A ruled entry: risk dot, title, optional right-hand tag, then detail."""
    tag_html = f"<span class='ts-tag'>{tag}</span>" if tag else ""
    return (
        f"<div class='ts-entry'><div class='ts-entry-head'>"
        f"<b>{dot(color)}{title}</b>{tag_html}</div>"
        f"<div class='ts-entry-body'>{md_bold(body)}</div></div>"
    )


def stat(label: str, value: str, sub: str = "", color: str = INK) -> str:
    """A labelled figure under a hairline."""
    return (
        f"<div class='ts-stat'><span>{label}</span>"
        f"<b>{dot(color)}{value}</b><small>{sub}</small></div>"
    )


def banner(text: str, color: str) -> str:
    """The one-sentence verdict that opens a section."""
    return f"<p class='ts-lede'>{dot(color)}<span>{md_bold(text)}</span></p>"


def pill(text: str, color: str) -> str:
    return f"<span class='ts-pill'>{dot(color)}{text}</span>"


# =============================================================================
# Module 3 feature charts
#
# Each of the six Module 3 features renders its own separate report, so each
# gets its own dedicated figure rather than sharing a generic one.
# =============================================================================


def runway_chart(report) -> go.Figure:
    """
    Feature 1 — observed resistance, the fitted curve, and the projection cone.

    Three visually distinct layers, because conflating them would be exactly the
    dishonesty this feature exists to avoid: solid markers are OBSERVED data,
    the solid line is the FIT to those points, and the dashed line plus shaded
    band is EXTRAPOLATION. A reader must be able to see at a glance where the
    evidence stops and the model starts.
    """
    from .surveillance import VIABILITY_THRESHOLD

    fig = go.Figure()
    fc = report.forecast

    # Projection cone first, so it sits behind everything else.
    if fc and fc.projected:
        pyears = sorted(fc.projected)
        fig.add_trace(go.Scatter(
            x=pyears + pyears[::-1],
            y=[fc.hi[y] for y in pyears] + [fc.lo[y] for y in pyears][::-1],
            fill="toself", fillcolor="rgba(203,99,48,0.12)",
            line=dict(width=0), hoverinfo="skip", showlegend=False,
        ))

    all_years = [p.year for p in report.points] + list(fc.projected if fc else [])
    if all_years:
        fig.add_shape(
            type="line", x0=min(all_years), x1=max(all_years),
            y0=VIABILITY_THRESHOLD, y1=VIABILITY_THRESHOLD,
            line=dict(color=MUTED, width=1.5, dash="dash"),
        )
        fig.add_annotation(
            x=min(all_years), y=VIABILITY_THRESHOLD, xanchor="left", yanchor="bottom",
            text=f"{VIABILITY_THRESHOLD:.0f}% — commercial viability line",
            showarrow=False, font=dict(color=MUTED, size=11),
        )

    if fc and fc.fitted:
        fyears = sorted(fc.fitted)
        fig.add_trace(go.Scatter(
            x=fyears, y=[fc.fitted[y] for y in fyears],
            mode="lines", name="Fitted trend",
            line=dict(color=ACCENT, width=2.5),
        ))

    if fc and fc.projected:
        pyears = sorted(fc.projected)
        last_fit = max(fc.fitted) if fc.fitted else pyears[0]
        bridge = [last_fit] + pyears
        bvals = [fc.fitted.get(last_fit, fc.projected[pyears[0]])] + [
            fc.projected[y] for y in pyears
        ]
        fig.add_trace(go.Scatter(
            x=bridge, y=bvals, mode="lines", name="Projection",
            line=dict(color=RISK_COLORS["High"], width=2.5, dash="dash"),
        ))

    obs = [p for p in report.points if p.comparable]
    held = [p for p in report.points if not p.comparable]
    if obs:
        fig.add_trace(go.Scatter(
            x=[p.year for p in obs], y=[p.percent for p in obs],
            mode="markers", name="Observed (in fit)",
            marker=dict(color=ACCENT, size=9, line=dict(color=PANEL, width=2)),
        ))
    if held:
        fig.add_trace(go.Scatter(
            x=[p.year for p in held], y=[p.percent for p in held],
            mode="markers", name="Observed (excluded — see notes)",
            marker=dict(color=MUTED, size=9, symbol="circle-open",
                        line=dict(color=MUTED, width=2)),
        ))

    if report.launch_pct is not None:
        fig.add_trace(go.Scatter(
            x=[report.launch_year], y=[report.launch_pct],
            mode="markers+text", name="At launch",
            marker=dict(color=report.color, size=15, symbol="diamond",
                        line=dict(color=PANEL, width=2)),
            text=[f" {report.launch_pct:.0f}%"], textposition="middle right",
            textfont=dict(color=INK, size=13),
        ))

    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=11),
        xaxis=dict(title="Year", gridcolor=PANEL_EDGE, zeroline=False),
        yaxis=dict(title="% resistant", range=[0, 100], gridcolor=PANEL_EDGE,
                   zeroline=False),
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=10)),
        hovermode="x unified",
    )
    return fig


def portfolio_heatmap(report) -> go.Figure:
    """Feature 3 — candidates x organisms, coloured by predicted resistance."""
    cands = [c.name for c in report.candidates]
    orgs = list(report.organisms)

    z, text = [], []
    for c in cands:
        zrow, trow = [], []
        for o in orgs:
            cell = report.cells.get((c, o))
            if cell is None or cell.resistance is None:
                zrow.append(None)
                trow.append("—")
            else:
                zrow.append(cell.resistance * 100)
                trow.append(f"{cell.symbol} {cell.resistance:.0%}")
        z.append(zrow)
        text.append(trow)

    fig = go.Figure(go.Heatmap(
        z=z, x=[o.replace(" (", "<br>(") for o in orgs], y=cands,
        text=text, texttemplate="%{text}",
        textfont=dict(size=13),  # no colour: Plotly picks dark or light per cell
        # One hue, pale to wine: more colour means more resistance.
        colorscale=[[0.0, "#F1F4F0"], [0.35, "#EBD3CF"], [0.7, "#C46970"], [1.0, SEVERE]],
        zmin=0, zmax=100,
        showscale=False,  # every cell carries its own figure
        hovertemplate="%{y} vs %{x}<br>predicted resistance %{z:.0f}%<extra></extra>",
        xgap=3, ygap=3,
    ))
    fig.update_layout(
        height=max(240, 70 * len(cands) + 110),
        margin=dict(l=10, r=10, t=54, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=11),
        xaxis=dict(side="top", tickangle=0, tickfont=dict(size=12)),
        yaxis=dict(autorange="reversed", tickfont=dict(size=11)),
    )
    return fig


def value_waterfall(report) -> go.Figure:
    """Feature 5 — cumulative spend up to the phase where the problem surfaces."""
    reached = [ln for ln in report.lines if ln.reached]
    labels = [ln.phase for ln in reached] + ["Total exposed", "With TrialSense"]
    # The last column stands on its own baseline: drawn as a step down from the
    # total, a ₹0.02 crore screen came out as tall as the total itself.
    values = [ln.cost for ln in reached] + [0.0, report.cost_with]
    measures = ["relative"] * len(reached) + ["total", "absolute"]

    fig = go.Figure(go.Waterfall(
        orientation="v",
        measure=measures,
        x=labels,
        y=values,
        text=[f"{ln.cost:.0f}" for ln in reached]
        + [f"{report.cost_without:.0f}", f"{report.cost_with:.2f}"],
        textposition="outside",
        textfont=dict(color=INK, size=11),
        connector=dict(line=dict(color=PANEL_EDGE, width=1)),
        width=0.5,
        cliponaxis=False,
        # Money, not risk, so it stays out of the risk colours.
        increasing=dict(marker=dict(color="#A7BBB0")),
        totals=dict(marker=dict(color=ACCENT)),
    ))
    fig.update_layout(
        height=330, margin=dict(l=10, r=10, t=34, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=11),
        yaxis=dict(title="Rs crore", gridcolor=PANEL_EDGE, zeroline=False),
        showlegend=False,
    )
    return fig


def mobility_chart(report) -> go.Figure:
    """Feature 6 — detected determinants ranked by how fast they spread."""
    if not report.entries:
        fig = go.Figure()
        fig.update_layout(
            height=180, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=MUTED),
            annotations=[dict(text="No determinants detected", showarrow=False,
                              font=dict(color=MUTED, size=13))],
            xaxis=dict(visible=False), yaxis=dict(visible=False),
        )
        return fig

    entries = sorted(report.entries, key=lambda e: e.gene.spread_multiplier)
    names = [e.gene.name for e in entries]
    mults = [e.gene.spread_multiplier for e in entries]
    colors = [
        RISK_COLORS["Severe"] if m >= 2.5
        else RISK_COLORS["High"] if m >= 1.8
        else RISK_COLORS["Moderate"] if m > 1.0
        else RISK_COLORS["Low"]
        for m in mults
    ]
    labels = [e.label for e in entries]

    fig = go.Figure(go.Bar(
        x=mults, y=names, orientation="h",
        marker=dict(color=colors, cornerradius=3),
        width=0.45,
        text=[f"  {l}" for l in labels],
        textposition="outside",
        textfont=dict(color=MUTED, size=10),
        hovertemplate="%{y}<br>spread factor %{x:.1f}x<extra></extra>",
    ))
    fig.add_shape(
        type="line", x0=1.0, x1=1.0, y0=-0.5, y1=len(names) - 0.5,
        line=dict(color=MUTED, width=1, dash="dot"),
    )
    fig.update_layout(
        height=max(200, 46 * len(names) + 80),
        margin=dict(l=10, r=170, t=26, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=11),
        xaxis=dict(title="Spread factor vs a chromosomal mutation (1.0x)",
                   gridcolor=PANEL_EDGE, zeroline=False, range=[0, 3.6]),
        yaxis=dict(tickfont=dict(size=11)),
        showlegend=False,
    )
    return fig


def novelty_map(report) -> go.Figure:
    """Feature 4 — where along the genome the unexplained segments sit."""
    L = max(1, report.sequence_length)
    fig = go.Figure()

    fig.add_shape(
        type="rect", x0=0, x1=L, y0=0.38, y1=0.62,
        fillcolor=palette.WASH, line=dict(color=PANEL_EDGE, width=1),
    )
    for seg in report.segments:
        fig.add_shape(
            type="rect", x0=seg.start, x1=seg.end, y0=0.30, y1=0.70,
            fillcolor=RISK_COLORS["Moderate"], line=dict(width=0),
        )
        fig.add_annotation(
            x=(seg.start + seg.end) / 2, y=0.80,
            text=f"{seg.length:,} bp unexplained", showarrow=False,
            font=dict(color=MUTED, size=11),
        )

    fig.update_layout(
        height=160, margin=dict(l=10, r=10, t=34, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=11),
        xaxis=dict(title="Position (bp)", range=[0, L], gridcolor=PANEL_EDGE,
                   zeroline=False),
        yaxis=dict(visible=False, range=[0, 1]),
        showlegend=False,
    )
    return fig


def source_comparison_chart(series_by_source: dict) -> go.Figure:
    """
    Feature 1 side panel — the same organism and class from different
    surveillance programmes, plotted together.

    Showing that official sources disagree is a deliberate honesty move. It
    mirrors the documented AMRFinder-vs-ResFinder divergence, and it is a far
    stronger position than quietly picking whichever series flatters us.
    """
    fig = go.Figure()
    # Identity, not risk, so these stay clear of the four risk colours.
    hues = [ACCENT, "#1A6FA8", "#C2702A", "#7A5C99"]
    for i, (label, series) in enumerate(series_by_source.items()):
        years = sorted(series)
        fig.add_trace(go.Scatter(
            x=years, y=[series[y] for y in years],
            mode="lines+markers", name=label,
            line=dict(color=hues[i % len(hues)], width=2),
            marker=dict(size=7),
        ))
    fig.update_layout(
        height=290, margin=dict(l=10, r=10, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=11),
        xaxis=dict(title="Year", gridcolor=PANEL_EDGE, zeroline=False),
        yaxis=dict(title="% resistant", range=[0, 100], gridcolor=PANEL_EDGE,
                   zeroline=False),
        legend=dict(orientation="h", y=-0.25, x=0, font=dict(size=10)),
        hovermode="x unified",
    )
    return fig
