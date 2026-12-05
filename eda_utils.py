"""
eda_utils.py
Small helper module for the Olympic History EDA notebook (CSB314 CA4).

Functions that are reused in many places live here instead of being
copy-pasted into notebook cells. The notebook imports them with:

    import eda_utils as eu
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.io as pio
import plotly.graph_objects as go

# ----------------------------------------------------------------------
# 1. One colour palette for every chart in the project
# ----------------------------------------------------------------------
PALETTE = {
    "primary": "#6C7BD9",   # periwinkle
    "mint":    "#4FB59A",
    "coral":   "#E8806F",
    "sand":    "#E9B949",
    "lilac":   "#A28BD4",
    "slate":   "#4A5568",
    "light":   "#E6E9F5",
}
SEX_COLORS = {"M": PALETTE["primary"], "F": PALETTE["coral"]}
SEASON_COLORS = {"Summer": PALETTE["sand"], "Winter": PALETTE["mint"]}
MEDAL_COLORS = {"Gold": "#D4A72C", "Silver": "#9CA3AF", "Bronze": "#B87333"}
CYCLE = [PALETTE[k] for k in ["primary", "coral", "mint", "sand", "lilac", "slate"]]


def set_plot_style():
    """Apply one clean, consistent look to Matplotlib, Seaborn and Plotly."""
    sns.set_theme(style="whitegrid", palette=CYCLE)
    plt.rcParams.update({
        "figure.figsize": (9, 4.8),
        "figure.dpi": 100,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 11,
        "axes.labelcolor": PALETTE["slate"],
        "axes.edgecolor": "#CBD2E1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#EDF0F7",
        "xtick.color": PALETTE["slate"],
        "ytick.color": PALETTE["slate"],
        "legend.frameon": False,
        "font.family": "DejaVu Sans",
    })
    template = go.layout.Template(pio.templates["plotly_white"])
    template.layout.colorway = CYCLE
    template.layout.font = dict(family="Segoe UI, Arial", color=PALETTE["slate"])
    template.layout.title = dict(x=0.02, font=dict(size=17))
    pio.templates["olympic"] = template
    pio.templates.default = "olympic"
    return PALETTE


# ----------------------------------------------------------------------
# 2. Data-quality helpers
# ----------------------------------------------------------------------
def missing_report(df):
    """Return a table with the count and % of missing values per column."""
    report = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "dtype": df.dtypes.astype(str),
    })
    return report.sort_values("missing_pct", ascending=False)


def iqr_outliers(series, k=1.5):
    """Flag outliers with the IQR rule: below Q1 - k*IQR or above Q3 + k*IQR.

    Returns (boolean mask aligned to the series, (lower, upper) bounds).
    """
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    mask = (series < lower) | (series > upper)
    return mask, (lower, upper)


def zscore_outliers(series, threshold=3.0):
    """Flag values whose |Z-score| is above the threshold. Returns a mask."""
    z = (series - series.mean()) / series.std()
    return z.abs() > threshold


def empirical_rule(series):
    """% of values within mean +/- 1, 2, 3 SD, next to the 68-95-99.7 rule."""
    s = series.dropna()
    mean, sd = s.mean(), s.std()
    rows = []
    for k, expected in zip([1, 2, 3], [68.27, 95.45, 99.73]):
        within = s.between(mean - k * sd, mean + k * sd).mean() * 100
        rows.append({"range": f"mean ± {k} SD",
                     "observed_%": round(within, 2),
                     "expected_% (normal)": expected})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 3. Domain helper: count medals correctly
# ----------------------------------------------------------------------
def event_medals(df):
    """Keep one row per medal actually awarded.

    In team events (e.g. football) every team member has a medal row, so
    counting rows would give one country 11+ golds for one match. A medal
    is unique on (Games, Event, NOC, Medal).
    """
    medals = df[df["Medal"].isin(["Gold", "Silver", "Bronze"])]
    return medals.drop_duplicates(subset=["Games", "Event", "NOC", "Medal"])


def add_bar_labels(ax, fmt="{:,.0f}", padding=3, fontsize=9):
    """Write the value at the end of every bar in a Matplotlib bar chart."""
    for container in ax.containers:
        ax.bar_label(container, labels=[fmt.format(v) for v in container.datavalues],
                     padding=padding, fontsize=fontsize, color=PALETTE["slate"])
