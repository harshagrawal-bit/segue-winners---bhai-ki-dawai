"""
TrialSense — every colour in the interface, in one place.

The rule: colour means risk and nothing else. Page furniture is ink, pine and
hairlines; anything green, ochre, rust or wine is telling you how risky a
result is. Widget colours come from .streamlit/config.toml, which repeats INK,
ACCENT, WASH and LINE because Streamlit reads its theme before any Python runs.

The four risk steps were checked for colour-blind separation on white (worst
adjacent pair dE 15.2). MODERATE is under 3:1 contrast, so it is only ever used
as a mark beside a written label, never as text.
"""

from __future__ import annotations

# --- Page -------------------------------------------------------------------
INK = "#16241F"
MUTED = "#55645D"
SURFACE = "#FFFFFF"
WASH = "#F3F6F2"
LINE = "#DDE4DD"
ACCENT = "#1F4D3D"

# --- Risk -------------------------------------------------------------------
LOW = "#23906A"
MODERATE = "#E0A92F"
HIGH = "#CB6330"
SEVERE = "#9B1F33"
NEUTRAL = "#94A19A"  # not assessed / informational
