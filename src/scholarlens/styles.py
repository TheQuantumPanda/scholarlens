"""Centralized visual design system for ScholarLens.

All custom styling is defined here and injected once at app launch.
Design principles:
- Premium academic research workspace aesthetic
- Dark graphite/navy foundation (#0E1520) with multiple surface depth layers
- Clear steel-blue accent (#5B9BD5)
- Highly legible typography hierarchy
- Native Streamlit controls styled to look like an integrated custom product
"""

import streamlit as st

_CSS = """
/* ─────────────────────────────────────────────────────────
   DESIGN TOKENS & SURFACE HIERARCHY
───────────────────────────────────────────────────────── */
:root {
  --sl-bg-base:       #0E1520;
  --sl-bg-sidebar:    #0B1119;
  --sl-bg-surface:    #141E2C;
  --sl-bg-card:       #162232;
  --sl-bg-raised:     #1C2A3D;
  --sl-bg-inset:      #101722;

  --sl-accent:        #5B9BD5;
  --sl-accent-hover:  #6FA6DB;
  --sl-accent-dim:    rgba(91, 155, 213, 0.14);
  --sl-accent-glow:   rgba(91, 155, 213, 0.25);

  --sl-success:       #3FB07C;
  --sl-success-dim:   rgba(63, 176, 124, 0.12);
  --sl-warn:          #E8A838;
  --sl-warn-dim:      rgba(232, 168, 56, 0.12);
  --sl-danger:        #D96060;
  --sl-danger-dim:    rgba(217, 96, 96, 0.12);

  --sl-border-quiet:  #1D2A3A;
  --sl-border-card:   #253549;
  --sl-border-raised: #344862;

  --sl-text:          #E4EBF2;
  --sl-text-2:        #9EB0C2;
  --sl-text-3:        #687D94;

  --sl-radius-sm:     6px;
  --sl-radius-md:     8px;
  --sl-radius-lg:     12px;
}

/* ─────────────────────────────────────────────────────────
   GLOBAL BASE
───────────────────────────────────────────────────────── */
.stApp {
  background: var(--sl-bg-base) !important;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  color: var(--sl-text) !important;
}

[data-testid="stHeader"] {
  background: transparent !important;
}

[data-testid="stMainBlockContainer"] {
  max-width: 1180px;
  padding-top: 2.25rem;
  padding-bottom: 4rem;
}

/* ─────────────────────────────────────────────────────────
   TYPOGRAPHY HIERARCHY
───────────────────────────────────────────────────────── */
h1, h2, h3, h4, h5, h6 {
  font-weight: 600 !important;
  letter-spacing: -0.025em !important;
  color: var(--sl-text) !important;
}
h1 { font-size: 1.85rem !important; line-height: 1.2 !important; margin-bottom: 0.35rem !important; }
h2 { font-size: 1.35rem !important; margin-top: 1.25rem !important; margin-bottom: 0.35rem !important; }
h3 { font-size: 1.15rem !important; margin-top: 1rem !important; }
h4 {
  font-size: 0.85rem !important;
  font-weight: 700 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  color: var(--sl-text-3) !important;
  margin-top: 1.5rem !important;
  margin-bottom: 0.6rem !important;
}

p, [data-testid="stMarkdownContainer"] p {
  color: var(--sl-text-2);
  line-height: 1.6;
}

[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  color: var(--sl-text-3) !important;
  font-size: 0.8rem !important;
  opacity: 1 !important;
}

/* ─────────────────────────────────────────────────────────
   TEXT BLOCKS (st.text) — ELEVATE FROM MONOSPACE DUMP
───────────────────────────────────────────────────────── */
[data-testid="stText"] {
  font-family: inherit !important;
  font-size: 0.88rem !important;
  color: var(--sl-text-2) !important;
  line-height: 1.55 !important;
  margin-bottom: 0.25rem !important;
}
[data-testid="stText"] pre {
  font-family: inherit !important;
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  margin: 0 !important;
  color: inherit !important;
  font-size: inherit !important;
  white-space: pre-wrap !important;
}

/* ─────────────────────────────────────────────────────────
   SIDEBAR & REAL APP NAVIGATION
───────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: var(--sl-bg-sidebar) !important;
  border-right: 1px solid var(--sl-border-quiet) !important;
}

[data-testid="stSidebarUserContent"] {
  padding-top: 1.25rem !important;
  padding-left: 1rem !important;
  padding-right: 1rem !important;
}

/* Hide the native radio circle bullets */
[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child {
  display: none !important;
}

/* Turn radio items into full-width navigation pills */
[data-testid="stSidebar"] [data-baseweb="radio"] {
  padding: 8px 12px !important;
  margin: 2px 0 !important;
  border-radius: var(--sl-radius-md) !important;
  transition: all 0.15s ease !important;
  width: 100% !important;
  cursor: pointer !important;
  background: transparent !important;
}

[data-testid="stSidebar"] [data-baseweb="radio"]:hover {
  background: rgba(255, 255, 255, 0.04) !important;
}

[data-testid="stSidebar"] [data-baseweb="radio"] label,
[data-testid="stSidebar"] [data-baseweb="radio"] p {
  color: var(--sl-text-2) !important;
  font-size: 0.88rem !important;
  font-weight: 500 !important;
  margin: 0 !important;
}

/* Active navigation item */
[data-testid="stSidebar"] [data-baseweb="radio"]:has(input:checked) {
  background: var(--sl-accent-dim) !important;
  border-left: 3px solid var(--sl-accent) !important;
}

[data-testid="stSidebar"] [data-baseweb="radio"]:has(input:checked) label,
[data-testid="stSidebar"] [data-baseweb="radio"]:has(input:checked) p {
  color: #FFFFFF !important;
  font-weight: 600 !important;
}

/* ─────────────────────────────────────────────────────────
   CONTAINERS & RAISED CARDS
───────────────────────────────────────────────────────── */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--sl-bg-card) !important;
  border: 1px solid var(--sl-border-card) !important;
  border-radius: var(--sl-radius-lg) !important;
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25) !important;
  padding: 0.25rem !important;
  transition: border-color 0.15s, box-shadow 0.15s !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: var(--sl-border-raised) !important;
}

/* Nested containers inside expanders (Evidence inspector) */
[data-testid="stExpander"] div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--sl-bg-inset) !important;
  border: 1px solid var(--sl-border-quiet) !important;
  border-radius: var(--sl-radius-md) !important;
  box-shadow: none !important;
}

/* ─────────────────────────────────────────────────────────
   DASHBOARD METRICS (KPI STRIP)
───────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
  background: var(--sl-bg-card) !important;
  border: 1px solid var(--sl-border-card) !important;
  border-radius: var(--sl-radius-lg) !important;
  padding: 0.85rem 1.15rem !important;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.2) !important;
}

[data-testid="stMetricLabel"] {
  font-size: 0.72rem !important;
  font-weight: 700 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  color: var(--sl-text-3) !important;
  opacity: 1 !important;
}

[data-testid="stMetricValue"] {
  font-size: 1.75rem !important;
  font-weight: 700 !important;
  color: var(--sl-text) !important;
  letter-spacing: -0.03em !important;
}

/* ─────────────────────────────────────────────────────────
   EXPANDERS (EVIDENCE INSPECTOR)
───────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
  background: var(--sl-bg-inset) !important;
  border: 1px solid var(--sl-border-quiet) !important;
  border-radius: var(--sl-radius-md) !important;
  overflow: hidden !important;
  margin-top: 0.4rem !important;
  margin-bottom: 0.4rem !important;
}

[data-testid="stExpander"] summary {
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  color: var(--sl-accent) !important;
  padding: 0.55rem 0.85rem !important;
  transition: background 0.15s !important;
}

[data-testid="stExpander"] summary:hover {
  background: rgba(91, 155, 213, 0.06) !important;
}

/* ─────────────────────────────────────────────────────────
   FILE UPLOADER
───────────────────────────────────────────────────────── */
[data-testid="stFileUploader"] section {
  background: var(--sl-bg-card) !important;
  border: 2px dashed var(--sl-border-raised) !important;
  border-radius: var(--sl-radius-lg) !important;
  padding: 1.75rem 1.25rem !important;
  transition: border-color 0.2s, background 0.2s !important;
}

[data-testid="stFileUploader"] section:hover {
  border-color: var(--sl-accent) !important;
  background: rgba(91, 155, 213, 0.04) !important;
}

/* ─────────────────────────────────────────────────────────
   BUTTONS HIERARCHY
───────────────────────────────────────────────────────── */
/* Primary */
.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"] {
  background: linear-gradient(135deg, #5B9BD5 0%, #4682B4 100%) !important;
  border: none !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
  border-radius: var(--sl-radius-md) !important;
  padding: 0.45rem 1.15rem !important;
  box-shadow: 0 2px 8px var(--sl-accent-glow) !important;
  transition: all 0.15s ease !important;
}

.stButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #6FA6DB 0%, #528EB8 100%) !important;
  box-shadow: 0 4px 14px var(--sl-accent-glow) !important;
  transform: translateY(-1px);
}

/* Secondary */
.stButton > button[kind="secondary"],
.stButton > button[data-testid="baseButton-secondary"],
.stDownloadButton > button,
[data-testid="stPopover"] > button {
  background: rgba(255, 255, 255, 0.03) !important;
  border: 1px solid var(--sl-border-card) !important;
  color: var(--sl-text-2) !important;
  border-radius: var(--sl-radius-md) !important;
  font-weight: 500 !important;
  transition: all 0.15s ease !important;
}

.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover,
[data-testid="stPopover"] > button:hover {
  border-color: var(--sl-accent) !important;
  color: var(--sl-text) !important;
  background: rgba(91, 155, 213, 0.06) !important;
}

[data-testid="stPopoverBody"] {
  background: var(--sl-bg-surface) !important;
  border: 1px solid var(--sl-border-card) !important;
  border-radius: var(--sl-radius-lg) !important;
}

/* Focus */
button:focus-visible, input:focus-visible, textarea:focus-visible {
  outline: 2px solid var(--sl-accent) !important;
  outline-offset: 2px !important;
}

/* ─────────────────────────────────────────────────────────
   STATUS BADGES / PILLS
───────────────────────────────────────────────────────── */
[data-testid="stBadge"] {
  border-radius: 99px !important;
  font-size: 0.72rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.04em !important;
  text-transform: uppercase !important;
  padding: 3px 10px !important;
}

/* ─────────────────────────────────────────────────────────
   COMPARISON MATRIX TABLE (st.table) — WRAPPED TEXT & NO OVERFLOW
───────────────────────────────────────────────────────── */
[data-testid="stTable"] {
  border: 1px solid var(--sl-border-card) !important;
  border-radius: var(--sl-radius-lg) !important;
  overflow-x: auto !important;
  background: var(--sl-bg-card) !important;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25) !important;
  margin-top: 0.5rem !important;
  margin-bottom: 1.25rem !important;
}

[data-testid="stTable"] table {
  width: 100% !important;
  border-collapse: collapse !important;
  table-layout: auto !important;
  margin: 0 !important;
}

[data-testid="stTable"] th {
  background: var(--sl-bg-raised) !important;
  color: var(--sl-text) !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  padding: 12px 16px !important;
  border-bottom: 2px solid var(--sl-border-card) !important;
  border-right: 1px solid var(--sl-border-quiet) !important;
  text-align: left !important;
  white-space: normal !important;
  word-break: normal !important;
  overflow-wrap: anywhere !important;
  line-height: 1.4 !important;
}

[data-testid="stTable"] th:last-child {
  border-right: none !important;
}

[data-testid="stTable"] td {
  padding: 14px 16px !important;
  border-bottom: 1px solid var(--sl-border-quiet) !important;
  border-right: 1px solid var(--sl-border-quiet) !important;
  color: var(--sl-text-2) !important;
  font-size: 0.88rem !important;
  line-height: 1.6 !important;
  white-space: normal !important;
  word-break: normal !important;
  overflow-wrap: anywhere !important;
  vertical-align: top !important;
}

[data-testid="stTable"] td:last-child {
  border-right: none !important;
}

[data-testid="stTable"] td:first-child,
[data-testid="stTable"] th:first-child {
  font-weight: 600 !important;
  color: var(--sl-text) !important;
  min-width: 160px !important;
  max-width: 210px !important;
  position: sticky !important;
  left: 0 !important;
  z-index: 2 !important;
}

[data-testid="stTable"] th:first-child {
  background: var(--sl-bg-raised) !important;
  z-index: 3 !important;
}

[data-testid="stTable"] td:first-child {
  background: var(--sl-bg-card) !important;
}

[data-testid="stTable"] td:not(:first-child),
[data-testid="stTable"] th:not(:first-child) {
  min-width: 260px !important;
}

[data-testid="stTable"] tr:last-child td {
  border-bottom: none !important;
}

[data-testid="stTable"] tr:hover td {
  background: rgba(255, 255, 255, 0.02) !important;
}

[data-testid="stTable"] tr:hover td:first-child {
  background: var(--sl-bg-surface) !important;
}

/* ─────────────────────────────────────────────────────────
   GENERATED MARKDOWN TABLES (Q&A / MULTIMODAL RESPONSES)
───────────────────────────────────────────────────────── */
[data-testid="stMarkdownContainer"] {
  max-width: 100% !important;
  overflow-x: auto !important;
}

[data-testid="stMarkdownContainer"] table {
  width: 100% !important;
  border-collapse: collapse !important;
  margin: 0.75rem 0 !important;
  background: var(--sl-bg-inset) !important;
  border: 1px solid var(--sl-border-card) !important;
  border-radius: var(--sl-radius-md) !important;
}

[data-testid="stMarkdownContainer"] th {
  background: var(--sl-bg-raised) !important;
  color: var(--sl-text) !important;
  font-weight: 600 !important;
  font-size: 0.84rem !important;
  padding: 10px 12px !important;
  border-bottom: 2px solid var(--sl-border-card) !important;
  border-right: 1px solid var(--sl-border-quiet) !important;
  text-align: left !important;
  white-space: nowrap !important;
}

[data-testid="stMarkdownContainer"] th:last-child,
[data-testid="stMarkdownContainer"] td:last-child {
  border-right: none !important;
}

[data-testid="stMarkdownContainer"] td {
  padding: 10px 12px !important;
  border-bottom: 1px solid var(--sl-border-quiet) !important;
  border-right: 1px solid var(--sl-border-quiet) !important;
  color: var(--sl-text-2) !important;
  font-size: 0.86rem !important;
  line-height: 1.5 !important;
  vertical-align: top !important;
  white-space: normal !important;
  word-break: normal !important;
  overflow-wrap: anywhere !important;
  min-width: 84px !important;
}

[data-testid="stMarkdownContainer"] tr:last-child td {
  border-bottom: none !important;
}

[data-testid="stMarkdownContainer"] tr:nth-child(even) td {
  background: rgba(255, 255, 255, 0.015) !important;
}

[data-testid="stDataFrame"] {
  border: 1px solid var(--sl-border-card) !important;
  border-radius: var(--sl-radius-lg) !important;
  overflow: hidden !important;
}

/* ─────────────────────────────────────────────────────────
   MODAL DIALOG (ENLARGED / FULLSCREEN VIEW)
───────────────────────────────────────────────────────── */
[data-testid="stDialog"] div[role="dialog"] {
  max-width: 95vw !important;
  width: 95vw !important;
  background: var(--sl-bg-surface) !important;
  border: 1px solid var(--sl-border-card) !important;
  border-radius: var(--sl-radius-lg) !important;
  box-shadow: 0 16px 64px rgba(0, 0, 0, 0.8) !important;
  padding: 1.5rem 1.75rem !important;
}

[data-testid="stDialog"] [data-testid="stDialogHeader"] {
  border-bottom: 1px solid var(--sl-border-quiet) !important;
  padding-bottom: 0.85rem !important;
  margin-bottom: 1rem !important;
}

[data-testid="stDialog"] [data-testid="stDialogHeader"] h2 {
  font-size: 1.4rem !important;
  font-weight: 700 !important;
  color: var(--sl-text) !important;
}

/* ─────────────────────────────────────────────────────────
   ALERTS / BANNERS
───────────────────────────────────────────────────────── */
[data-testid="stAlert"] {
  border-radius: var(--sl-radius-md) !important;
  border-width: 1px !important;
}

/* ─────────────────────────────────────────────────────────
   BRAND MARK & WORKSPACE DECORATIVE ELEMENTS
───────────────────────────────────────────────────────── */
.sl-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 0.25rem 0.25rem 0.9rem;
  border-bottom: 1px solid var(--sl-border-quiet);
  margin-bottom: 0.75rem;
}

.sl-brand-icon {
  width: 32px;
  height: 32px;
  background: var(--sl-accent);
  border-radius: 8px;
  display: grid;
  place-items: center;
  font-size: 16px;
  color: #FFFFFF;
  flex-shrink: 0;
}

.sl-brand-text {
  display: flex;
  flex-direction: column;
}

.sl-brand-name {
  font-size: 1.05rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  color: var(--sl-text);
  line-height: 1.1;
}

.sl-brand-sub {
  font-size: 0.68rem;
  color: var(--sl-text-3);
  letter-spacing: 0.02em;
  text-transform: uppercase;
}

.sl-workflow-strip {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 0.75rem;
  color: var(--sl-text-3);
  margin-top: 0.5rem;
  margin-bottom: 1rem;
}

.sl-workflow-step {
  padding: 3px 8px;
  background: var(--sl-bg-card);
  border: 1px solid var(--sl-border-quiet);
  border-radius: var(--sl-radius-sm);
  color: var(--sl-text-2);
  font-weight: 600;
  font-size: 0.72rem;
}

.sl-workflow-arrow {
  color: var(--sl-text-3);
  font-size: 0.72rem;
}

.sl-sidebar-meta {
  padding: 0.5rem 0.25rem 0;
  font-size: 0.72rem;
  color: var(--sl-text-3);
  border-top: 1px solid var(--sl-border-quiet);
  margin-top: 0.75rem;
}
"""


def apply() -> None:
    """Inject the ScholarLens centralized design system CSS."""
    st.html(f"<style>{_CSS}</style>")
