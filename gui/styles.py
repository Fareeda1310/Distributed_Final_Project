"""Single source of truth for colours, fonts and spacing.

Every widget in the GUI takes its look from here, so a Phase 2 screen that uses
these constants automatically matches the rest of the application.
"""

import sys

import customtkinter as ctk

APP_TITLE = "Distributed Processing Performance Analyzer"

# ---------------------------------------------------------------- palette (dark dashboard)
BG_APP = "#0F1623"
BG_SIDEBAR = "#0A101B"
BG_CARD = "#172033"
BG_INPUT = "#1E293B"
BG_HOVER = "#1F2B42"
BORDER = "#2A3650"

TEXT = "#E6EAF2"
TEXT_MUTED = "#8B97AD"
TEXT_DISABLED = "#5A667D"

ACCENT = "#4F8CFF"
ACCENT_HOVER = "#3B76E8"
SUCCESS = "#2DD4A0"
WARNING = "#F5B73B"
DANGER = "#F0605D"
DANGER_HOVER = "#D94A47"
NEUTRAL_BTN = "#2A3650"
NEUTRAL_BTN_HOVER = "#37466A"

LEVEL_COLORS = {"info": ACCENT, "success": SUCCESS, "warning": WARNING, "error": DANGER}

# ---------------------------------------------------------------- spacing
PAD_XS = 4
PAD_S = 8
PAD_M = 14
PAD_L = 20
RADIUS = 10
SIDEBAR_WIDTH = 224
RIGHT_PANEL_WIDTH = 350

FONT_FAMILY = "Segoe UI" if sys.platform.startswith("win") else "Helvetica"


def font(size=13, weight="normal"):
    """A CTkFont in the application typeface (must be called after a Tk root exists)."""
    return ctk.CTkFont(family=FONT_FAMILY, size=size, weight=weight)


def apply_theme():
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
