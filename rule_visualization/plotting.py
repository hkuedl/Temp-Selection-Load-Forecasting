"""Matplotlib-only RuleMatrix renderer with separate flow and text lanes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.font_manager import FontProperties
from matplotlib.offsetbox import AnnotationBbox, AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker

from .core import Bundle, Rule, RuleStats, interval_for

USE, NO, POS, NEG, GRID, MUTED = "#2C6DB2", "#D9822B", "#238B45", "#B54A4A", "#D8DDE3", "#7B8794"
CONDITION = "#278577"
LOAD_FILL = "#F2D5B5"
PREDICTION_FILL, PREDICTION_OUTLINE = "#F2D5B5", "#B58D68"
TEMPERATURE_CMAP = LinearSegmentedColormap.from_list(
    "temperature_blue_red", ["#2166AC", "#4393C3", "#92C5DE", "#D1E5F0",
                             "#FDDBC7", "#F4A582", "#D6604D", "#B2182B"], N=256)

# Flow composition and outgoing branches encode the same final decision.  Use a
# single light pair throughout the Sankey and its legend swatches.
USE_FLOW, NO_FLOW = "#9CCFE7", "#F2B394"
MATRIX_LEFT, MATRIX_RIGHT = -6.0, 214.5
MATRIX_SPAN = MATRIX_RIGHT - MATRIX_LEFT
DEFAULT_WIDTH_INCHES = 11.5 * MATRIX_SPAN / 187.0
FLOW_RIGHT, RULE_X, RULE_RIGHT = 21.0, 24.0, 27.0
HIST_X0, HIST_X1 = 30.5, 63.0
HISTORY_LABEL_FONTSIZE = 6.5


def _tag(artist, gid: str):
    """Attach a semantic artist ID for inspection without affecting the image."""
    artist.set_gid(gid)
    return artist


def _annotation_fontsize(fig):
    """Share the footer's readable size with headings and summary values."""
    return 6.33 * max(1., fig.get_figwidth() * 194.5 / MATRIX_SPAN / 7.16) + 1.0


def _to_physical(bundle: Bundle, feature: str, threshold: float, data_scale: float, data_offset: float) -> float:
    """Rule predicate -> discriminator feature -> physical display unit."""
    disc_value = threshold * bundle.rule_feature_scale[feature] + bundle.rule_feature_mean[feature]
    return disc_value * data_scale + data_offset


@dataclass
class DisplayRow:
    rules: list[Rule]
    stats: list[RuleStats]
    collapsed: bool = False
    @property
    def validation_n(self): return sum(x.validation_first_hit_count for x in self.stats)
    @property
    def validation_cov(self): return sum(x.coverage_validation for x in self.stats)
    @property
    def test_n(self): return sum(x.test_first_hit_count for x in self.stats)
    @property
    def test_cov(self): return sum(x.coverage_test for x in self.stats)
    @property
    def confidence(self):
        return np.average([x.confidence_validation for x in self.stats], weights=[max(x.validation_first_hit_count, 1) for x in self.stats])
    @property
    def gain(self):
        good = [x for x in self.stats if np.isfinite(x.forecast_gain_pp)]
        return np.average([x.forecast_gain_pp for x in good], weights=[x.test_first_hit_count for x in good]) if good else np.nan


@dataclass(frozen=True)
class MatrixLayout:
    temp: tuple[float, float]
    delta: tuple[float, float]
    calendar: dict[str, tuple[float, float]]
    decision: tuple[float, float]
    coverage: tuple[float, float]
    confidence: tuple[float, float]
    gain: tuple[float, float]


def _feature_used_anywhere(bundle: Bundle, prefix: str) -> bool:
    """Use the complete decision list, never just currently expanded rows."""
    return any(c.feature.startswith(prefix) for rule in bundle.rules for c in rule.conditions)


def _make_layout(bundle: Bundle, *, hide_unused_calendar_columns: bool) -> MatrixLayout:
    """Reserve readable widths and gutters for each feature and metric."""
    all_calendar = {
        "time": _feature_used_anywhere(bundle, "cal_hour_"),
        "weekday": _feature_used_anywhere(bundle, "cal_weekday_"),
        "holiday": _feature_used_anywhere(bundle, "cal_is_holiday"),
    }
    active = [name for name in ("time", "weekday", "holiday") if all_calendar[name] or not hide_unused_calendar_columns]
    calendar_widths = {"time": 7.0, "weekday": 11.0, "holiday": 11.0}
    calendar_w = sum(calendar_widths[name] for name in active) + max(0, len(active) - 1)
    delta_base = 22.0
    metric_base = {"decision": 18.0, "coverage": 11.0, "confidence": 10.0, "gain": 17.5}
    fixed_gaps = 3.0 + (3.0 if active else 0.) + 3.0 * 3
    available = MATRIX_RIGHT - 2.0 - 88.0
    required = delta_base + calendar_w + sum(metric_base.values()) + fixed_gaps
    extra = max(0., available - required)
    shares = (.60, .10, .10, .20) if 0 < len(active) < 3 else (.08, .20, .20, .52)
    delta_w = delta_base + shares[0] * extra
    metric_w = {
        "decision": metric_base["decision"],
        "coverage": metric_base["coverage"] + shares[1] * extra,
        "confidence": metric_base["confidence"] + shares[2] * extra,
        "gain": metric_base["gain"] + shares[3] * extra,
    }
    cursor = 88.0
    delta = (cursor, cursor + delta_w); cursor = delta[1] + 3.0
    calendar: dict[str, tuple[float, float]] = {}
    for name in active:
        calendar[name] = (cursor, cursor + calendar_widths[name])
        cursor = calendar[name][1] + 1.0
    if active:
        cursor -= 1.0
        cursor += 3.0
    columns = {}
    for name in ("decision", "coverage", "confidence", "gain"):
        columns[name] = (cursor, cursor + metric_w[name])
        cursor = columns[name][1] + 3.0
    return MatrixLayout(temp=(65.5, 84.0), delta=delta, calendar=calendar,
                        decision=columns["decision"], coverage=columns["coverage"],
                        confidence=columns["confidence"], gain=columns["gain"])


def make_display_rows(bundle: Bundle, *, min_coverage: float = 0., min_confidence: float = 0.,
                      collapse_low_coverage: bool = False, collapse_low_confidence: bool = False,
                      force_expand: Sequence[int] = (),
                      show_rule_ids: Sequence[int] | None = None) -> list[DisplayRow]:
    """Return individual rows plus compact, in-order groups of omitted rules.

    ``show_rule_ids`` is an exact display filter, except that the final default
    rule is always retained as an individual row.  Its selected original IDs
    always remain expanded, and every other unselected rule is folded with an
    adjacent unselected rule.  Folding rather than dropping preserves the
    Sankey's first-hit accounting and makes the omitted sample mass explicit.
    """
    by_id = {s.rule_id: s for s in bundle.stats}; forced = set(force_expand); result = []; pending = []
    available_ids = {r.id for r in bundle.rules}
    selected = None if show_rule_ids is None else set(show_rule_ids)
    if selected is not None:
        unknown = sorted(selected - available_ids)
        if unknown:
            raise ValueError(f"--show-rules contains unknown rule ID(s): {unknown}; available IDs: {sorted(available_ids)}")
        selected.update(rule.id for rule in bundle.rules if rule.is_default)
    def flush():
        nonlocal pending
        if pending: result.append(DisplayRow(pending, [by_id[r.id] for r in pending], True)); pending = []
    for rule in bundle.rules:
        stat = by_id[rule.id]
        if selected is not None:
            hidden = rule.id not in selected
        else:
            hidden = (not rule.is_default and rule.id not in forced and
                      ((collapse_low_coverage and stat.coverage_test < min_coverage) or
                       (collapse_low_confidence and stat.confidence_validation < min_confidence)))
        if hidden: pending.append(rule)
        else: flush(); result.append(DisplayRow([rule], [stat]))
    flush(); return result


def _range(values, pad=.06, include_zero=False):
    a, b = np.nanmin(values), np.nanmax(values)
    if include_zero: a, b = min(a, 0.), max(b, 0.)
    span = max(b - a, 1.)
    return a - span * pad, b + span * pad


def _map(v, lo, hi, x0, x1): return x0 + (np.clip(v, lo, hi) - lo) / (hi - lo) * (x1 - x0)


def _curve(ax, x0, y0, x1, y1, width, color, alpha=.9):
    """A smooth data-flow ribbon; width is in row-height units and scales with samples."""
    if width <= 0: return
    origin, unit = ax.transData.transform([(0., 0.), (1., 1.)])
    xy_ratio = abs((unit[0]-origin[0]) / (unit[1]-origin[1]))
    rise = y1-y0
    radius_x = min((x1-x0)*.85, rise/xy_ratio)
    elbow_x, k = x0+radius_x, .5522847498
    verts = [(x0, y0), (x0, y0+k*rise),
             (elbow_x-k*radius_x, y1), (elbow_x, y1), (x1, y1)]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.CURVE4, MplPath.LINETO]
    # Constant-width vector strokes measure thickness normal to the curve.
    width_points = width * abs(unit[1]-origin[1]) * 72 / ax.figure.dpi
    patch = PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=color,
                      linewidth=width_points, capstyle="butt", joinstyle="round",
                      alpha=alpha, zorder=1)
    ax.add_patch(patch)
    return patch


def _history_labels(bundle):
    """t is the latest observed anchor, not the future prediction timestamp."""
    step = bundle.dataset_config.step_hours
    return [r"$L_t$" if j == 0 else rf"$L_{{t-{j*step}}}$"
            for j in range(bundle.dataset_config.look_back_wins)]


def _draw_hist(ax, row, y, bundle, *, show_per_rule_load_labels=True):
    """One shared percentile axis per rule, with time labels under each bar."""
    labels = _history_labels(bundle)
    x0, x1 = HIST_X0, HIST_X1; w = (x1-x0)/len(labels); h = .64
    ref = np.sort(bundle.train_reference_load)
    rid = row.rules[0].id
    for q in (0, 25, 50, 75, 100):
        qy = y + h/2 - h*q/100
        _tag(ax.text(x0-.32,qy,str(q),ha="right",va="center",fontsize=5.3,color=MUTED),
             f"historical-load-axis-r{rid}-q{q}")
    for j, label in enumerate(labels):
        left = x0 + j*w + .23; width = w-.46
        for q in (0, 25, 50, 75, 100):
            qy = y + h/2 - h*q/100
            _tag(ax.plot([left-.15,left+width], [qy,qy], color="#CBD1D7", lw=.4,
                         ls=(0,(2,2.4)), zorder=4)[0], f"historical-load-grid-r{rid}-l{j}-q{q}")
        if show_per_rule_load_labels:
            # Tighten math spacing around the minus sign, and reserve a clear
            # gap even between adjacent three-digit lag labels.
            compact_label = label.replace("-", r"\!-\!")
            _tag(ax.text(left+width/2,y+h/2+.07,compact_label,ha="center",va="top",fontsize=HISTORY_LABEL_FONTSIZE,color="#46525D"),
                 f"historical-load-label-r{rid}-l{j}")
        _tag(ax.add_patch(FancyBboxPatch((left, y-h/2), width, h, boxstyle="round,pad=0.015,rounding_size=0.10", facecolor="#F4F5F6", edgecolor="#B9C0C7", linewidth=.45, alpha=.82, zorder=2)), f"historical-load-r{row.rules[0].id}-l{j}")
        if row.collapsed: continue
        lo, _, hi, _ = interval_for(row.rules[0], f"load_hist_{j}")
        if lo is None and hi is None: continue
        # Convert model-normalized thresholds to physical values before applying one common CDF.
        qlo = 0 if lo is None else 100*np.searchsorted(ref, _to_physical(bundle, f"load_hist_{j}", lo, bundle.load_scale, bundle.load_mean), side="right")/len(ref)
        qhi = 100 if hi is None else 100*np.searchsorted(ref, _to_physical(bundle, f"load_hist_{j}", hi, bundle.load_scale, bundle.load_mean), side="left")/len(ref)
        bottom = y+h/2 - h*qhi/100; height = max(0, h*(qhi-qlo)/100)
        _tag(ax.add_patch(FancyBboxPatch((left+.035, bottom), width-.07, height, boxstyle="round,pad=0.005,rounding_size=0.06", facecolor=LOAD_FILL, edgecolor="none", alpha=.94, zorder=3)), f"historical-load-fill-r{row.rules[0].id}-l{j}")
    if not row.collapsed:
        _tag(ax.text(RULE_X, y, f"r{row.rules[0].id}", ha="center", va="center", fontsize=_annotation_fontsize(ax.figure), color="#000000"), f"rule-id-r{row.rules[0].id}")


def _format_interval(lo, lower_closed, hi, upper_closed, unit):
    if lo is None and hi is None: return "—"
    if lo is None: return f"{('≤' if upper_closed else '<')} {hi:.1f}{unit}"
    if hi is None: return f"{('≥' if lower_closed else '>')} {lo:.1f}{unit}"
    return f"{('[' if lower_closed else '(')}{lo:.1f}, {hi:.1f}{(']' if upper_closed else ')')}{unit}"


def _temperature_gradient(ax, x0, x1, y, height, left, right, *, alpha, gid, clip, zorder):
    """Vector strips share one absolute temperature-to-colour mapping per figure."""
    edges = np.linspace(left, right, max(2, int(np.ceil(256*(right-left)/(x1-x0))))+1)
    vertices = [[(a, y-height/2), (b, y-height/2), (b, y+height/2), (a, y+height/2)]
                for a, b in zip(edges[:-1], edges[1:])]
    colours = TEMPERATURE_CMAP(((edges[:-1]+edges[1:])/2-x0)/(x1-x0))
    gradient = PolyCollection(vertices, facecolors=colours, edgecolors="none",
                              linewidths=0, antialiaseds=False, alpha=alpha, zorder=zorder)
    gradient.set_clip_path(clip)
    return _tag(ax.add_collection(gradient), gid)


def _draw_interval(ax, row, y, feature, x0, x1, lim, scale, offset, bundle, color=CONDITION, zero=False, unit=""):
    h = .28
    rid = row.rules[0].id
    for x, value, align in ((x0,lim[0],"left"),(x1,lim[1],"right")):
        _tag(ax.text(x,y-.28,f"{value:.0f} °C",ha=align,va="bottom",fontsize=6.7,color=MUTED),
             f"temperature-axis-r{rid}-{align}")
    frame = _tag(ax.add_patch(FancyBboxPatch((x0, y-h/2), x1-x0, h,
                    boxstyle="round,pad=0.01,rounding_size=0.06", facecolor="none",
                    edgecolor="#B9C0C7", linewidth=.48, zorder=2)), f"temperature-r{rid}")
    _temperature_gradient(ax, x0, x1, y, h, x0, x1, alpha=.45,
                          gid=f"temperature-background-r{rid}", clip=frame, zorder=1)
    if zero and lim[0] < 0 < lim[1]: _tag(ax.plot([_map(0,*lim,x0,x1)]*2, [y-.34,y+.34], color="#B87333", lw=.75, ls=(0,(2,2)), zorder=4)[0], "temperature-zero")
    lo, _, hi, _ = interval_for(row.rules[0], feature)
    lo_c, lo_closed, hi_c, hi_closed = interval_for(row.rules[0], feature)
    if lo is None and hi is None:
        return
    a = lim[0] if lo is None else _to_physical(bundle, feature, lo, scale, offset)
    b = lim[1] if hi is None else _to_physical(bundle, feature, hi, scale, offset)
    a, b = max(a,lim[0]), min(b,lim[1])
    left, right = _map(a,*lim,x0,x1), _map(b,*lim,x0,x1)
    if right > left:
        outline = _tag(ax.add_patch(FancyBboxPatch((left, y-h/2+.01), right-left, h-.02,
                         boxstyle="round,pad=0,rounding_size=0.04", facecolor="none",
                         edgecolor="#343A40", linewidth=1.0, zorder=4)), f"temperature-range-border-r{rid}")
        _temperature_gradient(ax, x0, x1, y, h-.02, left, right, alpha=1.0,
                              gid=f"temperature-fill-r{rid}", clip=outline, zorder=3)
    raw_lo = None if lo_c is None else _to_physical(bundle, feature, lo_c, scale, offset)
    raw_hi = None if hi_c is None else _to_physical(bundle, feature, hi_c, scale, offset)
    _tag(ax.text((x0+x1)/2,y+.37,_format_interval(raw_lo,lo_closed,raw_hi,hi_closed,unit),ha="center",va="top",fontsize=8.5,color="#000000"), f"temperature-value-r{rid}")


def _signed_magnitude_quantile(value: float, absolute_reference: np.ndarray, *, side: str = "right") -> float:
    """Map Δ to sign(Δ)·100·P(|Δ_ref| ≤ |Δ|), fixing Δ=0 at the origin."""
    if np.isclose(value, 0.):
        return 0.
    magnitude_q = 100 * np.searchsorted(absolute_reference, abs(value), side=side) / len(absolute_reference)
    return float(np.copysign(magnitude_q, value))


def _draw_prediction_delta_quantile(ax, row, y, bundle, x0=64, x1=78):
    """Signed-magnitude quantile interval for Δ = unrestricted − restricted.

    Both signs use the same validation-set |Δ| CDF.  This gives a symmetric
    coordinate system [-Q100, +Q100], while retaining the rule's original
    physical interval as a monotone range on that coordinate.
    """
    h, absolute_ref = .28, np.sort(np.abs(bundle.delta_reference_validation))
    rid = row.rules[0].id
    for x, label, align in ((x0,"−Q100","left"),((x0+x1)/2,"0","center"),(x1,"Q100","right")):
        _tag(ax.text(x,y-.34,label,ha=align,va="bottom",fontsize=6.7,color=MUTED),
             f"prediction-delta-axis-r{rid}-{align}")
    axis_y = y + .12
    _tag(ax.add_patch(FancyArrowPatch((x0, axis_y), (x1, axis_y),
                    arrowstyle="<->", mutation_scale=7.5, shrinkA=0, shrinkB=0,
                    linewidth=.9, color="#222222", zorder=4)), f"prediction-delta-r{rid}")
    zx = _map(0,-100,100,x0,x1)
    _tag(ax.plot([zx,zx],[y-.22,axis_y+.10],color="#1F252B",lw=.85,zorder=5)[0],
         "prediction-delta-zero")
    lo, lc, hi, uc = interval_for(row.rules[0],"pred_delta_u_minus_r")
    if lo is None and hi is None:
        return
    raw_lo = None if lo is None else _to_physical(bundle,"pred_delta_u_minus_r",lo,bundle.load_scale,0)
    raw_hi = None if hi is None else _to_physical(bundle,"pred_delta_u_minus_r",hi,bundle.load_scale,0)
    qlo = -100 if raw_lo is None else _signed_magnitude_quantile(raw_lo,absolute_ref)
    qhi = 100 if raw_hi is None else _signed_magnitude_quantile(raw_hi,absolute_ref)
    left,right = _map(qlo,-100,100,x0,x1),_map(qhi,-100,100,x0,x1)
    # One continuous patch preserves intervals that cross zero.
    if right > left:
        top = axis_y - h
        rx, ry = min(.65, (right-left)/4), .06
        vertices = [(left,axis_y), (left,top+ry), (left,top), (left+rx,top),
                    (right-rx,top), (right,top), (right,top+ry),
                    (right,axis_y), (left,axis_y)]
        codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
                 MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
                 MplPath.LINETO, MplPath.CLOSEPOLY]
        _tag(ax.add_patch(PathPatch(MplPath(vertices,codes), facecolor=PREDICTION_FILL,
                         edgecolor=PREDICTION_OUTLINE, hatch="///", linewidth=.7, zorder=3)),
             f"prediction-delta-fill-r{rid}")
    # Match the historical-load convention (Q25/Q50/Q75): Q precedes its
    # percentile, while the sign denotes the direction of prediction Δ.
    def qtext(q):
        return "0" if round(q) == 0 else f"{'' if q > 0 else '−'}Q{abs(q):.0f}"
    qlabel = (
        f"{'≥' if lc else '>'} {qtext(qlo)}" if raw_hi is None else
        f"{'≤' if uc else '<'} {qtext(qhi)}" if raw_lo is None else
        f"{'[' if lc else '('}{qtext(qlo)}, {qtext(qhi)}{']' if uc else ')'}"
    )
    _tag(ax.text((x0+x1)/2,y+.37,qlabel,ha="center",va="top",fontsize=8.5,color="#000000"), f"prediction-delta-value-r{rid}")


def _allowed_binary(rule: Rule, prefix: str, count: int, bundle: Bundle):
    if rule is None: return None
    allowed=[]
    for i in range(count):
        ok=True
        for c in rule.conditions:
            if c.feature.startswith(prefix):
                # These predicates use the second, discriminator-level
                # standardisation saved with RuleCOSI.  Evaluate the raw 0/1
                # candidate on that same scale rather than borrowing another
                # sample's calendar value.
                if prefix in {"cal_hour_", "cal_weekday_"}:
                    feature_index = int(c.feature.removeprefix(prefix))
                    raw_value = float(i == feature_index)
                else:
                    raw_value = float(i)
                v = np.float32(
                    (np.float32(raw_value) - np.float32(bundle.rule_feature_mean[c.feature]))
                    / np.float32(bundle.rule_feature_scale[c.feature])
                )
                ok &= bool(c.accepts(np.asarray([v]))[0])
        if ok: allowed.append(i)
    return allowed


def _draw_discrete(ax, row, y, prefix, count, x0, x1, bundle):
    w=(x1-x0)/count; allowed = None if row.collapsed else _allowed_binary(row.rules[0], prefix, count, bundle)
    used = None if row.collapsed else any(c.feature.startswith(prefix) for c in row.rules[0].conditions)
    for i in range(count):
        fc = "#F6F7F8" if not used else (CONDITION if i in allowed else "#E7EBEF")
        ax.add_patch(Rectangle((x0+i*w+.08,y-.20),w-.16,.40,facecolor=fc,edgecolor=GRID,lw=.3,zorder=2))


def _time_constraint_text(row: DisplayRow, bundle: Bundle) -> tuple[str, str]:
    """Summarise one-hot hour predicates as an intelligible textual constraint."""
    if row.collapsed:
        return ("⋯", MUTED) if any(c.feature.startswith("cal_hour_") for r in row.rules for c in r.conditions) else ("", MUTED)
    rule = row.rules[0]
    if not any(c.feature.startswith("cal_hour_") for c in rule.conditions):
        return "", MUTED
    allowed = _allowed_binary(rule, "cal_hour_", 24, bundle)
    excluded = [h for h in range(24) if h not in allowed]
    if not excluded:
        return "", MUTED
    if len(excluded) <= len(allowed):
        return "≠" + ",".join(f"{h:02d}" for h in excluded), "#33414C"
    return "=" + ",".join(f"{h:02d}" for h in allowed), "#33414C"


_WEEKDAY_ABBR = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _weekday_constraint_text(row: DisplayRow, bundle: Bundle) -> tuple[str, str]:
    """Compact text alternative to the original seven-cell weekday glyph."""
    if row.collapsed:
        return ("⋯", MUTED) if any(c.feature.startswith("cal_weekday_") for r in row.rules for c in r.conditions) else ("", MUTED)
    rule = row.rules[0]
    if not any(c.feature.startswith("cal_weekday_") for c in rule.conditions):
        return "", MUTED
    allowed = _allowed_binary(rule, "cal_weekday_", 7, bundle)
    excluded = [i for i in range(7) if i not in allowed]
    if not excluded:
        return "", MUTED
    if allowed == [0, 1, 2, 3, 4]:
        return "Mon–Fri", "#33414C"
    if len(excluded) <= len(allowed):
        return "≠" + ",".join(_WEEKDAY_ABBR[i] for i in excluded), "#33414C"
    if allowed and allowed == list(range(allowed[0], allowed[-1] + 1)):
        return f"{_WEEKDAY_ABBR[allowed[0]]}–{_WEEKDAY_ABBR[allowed[-1]]}", "#33414C"
    return "=" + ",".join(_WEEKDAY_ABBR[i] for i in allowed), "#33414C"


def _holiday_constraint_text(row: DisplayRow, bundle: Bundle) -> tuple[str, str]:
    """Display Workday emoji states, the complement of the saved holiday feature."""
    if row.collapsed:
        return "", MUTED
    rule = row.rules[0]
    if not any(c.feature == "cal_is_holiday" for c in rule.conditions):
        return "", MUTED
    allowed = _allowed_binary(rule, "cal_is_holiday", 2, bundle)
    if allowed == [1]:
        return "❌", "#33414C"
    if allowed == [0]:
        return "✅", "#33414C"
    return "", MUTED


def _draw_workday_icon(ax, x, y, state, gid, *, color="#000000", size=12):
    """Angular check/cross vectors with configurable colour and point size."""
    if not state:
        return
    icon = DrawingArea(size, size)
    scale = size / 12
    if state == "✅":
        mark = MplPath([(1.0, 6.0), (4.3, 2.3), (11.0, 9.7)],
                       [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO])
        mark = MplPath(mark.vertices * scale, mark.codes)
        icon.add_artist(PathPatch(mark, facecolor="none", edgecolor=color,
                                  lw=2.5 * scale, capstyle="butt", joinstyle="miter"))
    else:
        mark = MplPath([(2.6, 2.6), (9.4, 9.4), (2.6, 9.4), (9.4, 2.6)],
                       [MplPath.MOVETO, MplPath.LINETO, MplPath.MOVETO, MplPath.LINETO])
        mark = MplPath(mark.vertices * scale, mark.codes)
        icon.add_artist(PathPatch(mark, facecolor="none", edgecolor=color,
                                  lw=2.5 * scale, capstyle="butt"))
    _tag(ax.add_artist(AnnotationBbox(icon, (x, y), xycoords="data", frameon=False,
                                    pad=0, box_alignment=(.5, .5))), gid)


def draw_sankey_ribbon(ax, x0, y0, x1, y1, width, color):
    """Uniform-width cubic-Bezier stroke proportional to its sample count."""
    return _curve(ax, x0, y0, x1, y1, width, color, .90)


def draw_sankey_trunk(ax, y_positions, before_widths, after_widths, *, x, color="#C7CED5"):
    """One continuous residual trunk, smoothly narrowing at every split."""
    top, bottom = y_positions[0]-.62, y_positions[-1]+.62
    left, codes = [(x-before_widths[0]/2, top)], [MplPath.MOVETO]
    for y, before, after in zip(y_positions, before_widths, after_widths):
        left += [(x-before/2, y-.15), (x-before/2, y-.04), (x-after/2, y+.04), (x-after/2, y+.15)]
        codes += [MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    left.append((x-after_widths[-1]/2, bottom)); codes.append(MplPath.LINETO)
    right = [(x+after_widths[-1]/2, bottom)]
    right_codes = [MplPath.LINETO]
    for y, before, after in reversed(list(zip(y_positions, before_widths, after_widths))):
        right += [(x+after/2, y+.15), (x+after/2, y+.04), (x+before/2, y-.04), (x+before/2, y-.15)]
        right_codes += [MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    right.append((x+before_widths[0]/2, top)); right_codes.append(MplPath.LINETO)
    verts = left + right + [(x-before_widths[0]/2, top)]
    codes = codes + right_codes + [MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts,codes),facecolor=color,edgecolor="#B5BEC6",lw=.30,zorder=0))


def _draw_sankey_component(ax, y_positions, left_before, right_before, left_after, right_after, color, gid):
    """A coloured, continuous component of the residual stream (one final class)."""
    top, bottom = y_positions[0]-.62, y_positions[-1]+.62
    left, lc = [(left_before[0],top)], [MplPath.MOVETO]
    for y,lb,la in zip(y_positions,left_before,left_after):
        left += [(lb,y-.15),(lb,y-.04),(la,y+.04),(la,y+.15)]
        lc += [MplPath.LINETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4]
    left.append((left_after[-1],bottom)); lc.append(MplPath.LINETO)
    right, rc = [(right_after[-1],bottom)], [MplPath.LINETO]
    for y,rb,ra in reversed(list(zip(y_positions,right_before,right_after))):
        right += [(ra,y+.15),(ra,y+.04),(rb,y-.04),(rb,y-.15)]
        rc += [MplPath.LINETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4]
    right.append((right_before[0],top)); rc.append(MplPath.LINETO)
    _tag(ax.add_patch(PathPatch(MplPath(left+right+[(left_before[0],top)],lc+rc+[MplPath.CLOSEPOLY]),facecolor=color,edgecolor="white",lw=.34,zorder=0)), gid)


def _draw_flow(ax, rows, y_positions, total):
    """RuleMatrix-style two-layer waterfall: coloured composition + selector gates."""
    xleft, branch_x, full_width = MATRIX_LEFT + 1.0, 9.0, 4.5
    take = np.asarray([[sum(s.validation_first_hit_count for s in row.stats if s.decision == d) for d in (0,1)] for row in rows],dtype=float)
    # Column 0 is NoTemp (orange), column 1 is UseTemp (blue).  These are final
    # decision counts, so every component obeys its own flow conservation exactly.
    before = np.empty_like(take); after = np.empty_like(take)
    remaining = take.sum(axis=0)
    for i in range(len(rows)):
        before[i] = remaining; remaining = remaining-take[i]; after[i] = remaining
    # Give outgoing branches their own common display scale to make small
    # flows readable independently of trunk width. Preserve count ratios exactly.
    # Respect the actual table cells, including the shorter folded/default
    # boundary. Reserve a margin and use the tightest row to scale ALL branches.
    boundaries = np.r_[y_positions[0] - .55,
                       (y_positions[:-1] + y_positions[1:]) / 2,
                       y_positions[-1] + .54]
    upper_room = y_positions - boundaries[:-1]
    lower_room = boundaries[1:] - y_positions
    capacities = np.minimum(1.6 * np.minimum(upper_room, lower_room),
                            (np.diff(boundaries)-.08)/1.6)
    capacities = np.minimum(capacities, (lower_room-.022)/1.1)
    fractions = take.sum(axis=1) / total
    nonempty = fractions > 0
    origin, unit = ax.transData.transform([(0., 0.), (1., 1.)])
    xy_ratio = abs((unit[0]-origin[0]) / (unit[1]-origin[1]))
    branch_full_width = 3.25 * xy_ratio * 2.5
    if np.any(nonempty):
        branch_full_width = min(branch_full_width,
                                np.min(capacities[nonempty] / fractions[nonempty]))
    scale = full_width/total
    branch_scale = branch_full_width / total
    no_lb = np.full(len(rows),xleft); no_rb_b = xleft+before[:,0]*scale; no_rb_a = xleft+after[:,0]*scale
    use_lb_b, use_lb_a = no_rb_b, no_rb_a
    use_rb_b = xleft+(before[:,0]+before[:,1])*scale; use_rb_a = xleft+(after[:,0]+after[:,1])*scale
    gate_positions = y_positions - .10
    _draw_sankey_component(ax,gate_positions,no_lb,no_rb_b,no_lb,no_rb_a,NO_FLOW,"sankey-flow-notemp")
    _draw_sankey_component(ax,gate_positions,use_lb_b,use_rb_b,use_lb_a,use_rb_a,USE_FLOW,"sankey-flow-usetemp")
    for i,(y,row) in enumerate(zip(y_positions,rows)):
        row_width = take[i].sum() * branch_scale
        # Exit through the node's bottom edge. Reserve enough node width
        # for the physical width of every outgoing stream at its vertical start.
        total_width = (before[i,0]+before[i,1])*scale
        gate_width = max(total_width+.20, row_width/xy_ratio+.20)
        source_cursor = xleft + gate_width - .20 - row_width/xy_ratio
        source_y = gate_positions[i] + .082
        branch_center = min(max(y+.18, source_y+.6*row_width),
                            boundaries[i+1]-.04-row_width/2)
        offset = -row_width / 2
        for decision in (0,1):
            n = take[i,decision]
            if not n: continue
            ribbon = n * branch_scale
            branch_y = branch_center + offset + ribbon / 2
            source_x = source_cursor + ribbon/xy_ratio/2
            source_cursor += ribbon/xy_ratio
            _tag(draw_sankey_ribbon(ax,source_x,source_y,branch_x,branch_y,ribbon,NO_FLOW if decision == 0 else USE_FLOW), f"sankey-branch-r{row.rules[0].id}-{'notemp' if decision == 0 else 'usetemp'}")
            offset += ribbon
        _tag(ax.add_patch(FancyBboxPatch((xleft-.10,gate_positions[i]-.082),gate_width,.164,boxstyle="round,pad=0.01,rounding_size=0.07",facecolor="white",edgecolor="#8A969F",lw=.42,zorder=3)), f"sankey-gate-r{row.rules[0].id}")
        # Keep first-hit coverage clear of both the outgoing ribbon and rule
        # labels, including the very wide final default-rule branch.
        _tag(ax.text(19.5,y,f"{100*row.validation_cov:.1f}%",ha="right",va="center",fontsize=_annotation_fontsize(ax.figure),fontweight="bold",color="#000000",zorder=6), f"sankey-coverage-r{row.rules[0].id}")


def _headers(ax, layout: MatrixLayout, *, calendar_glyphs: bool, history_labels=()):
    def mid(bounds): return (bounds[0] + bounds[1]) / 2
    primary_y, secondary_y, axis_y, rule_y = -1.26, -.80, -.65, -.55
    heading_size = _annotation_fontsize(ax.figure) - 1.0
    labels=[((MATRIX_LEFT+FLOW_RIGHT)/2,"Coverage\n(Val.)"),(RULE_X-.8,"Rule"),(mid((HIST_X0,HIST_X1)),"Historical\nLoad · Q (%)"),
            (((HIST_X1+layout.temp[0])/2 + (layout.temp[1]+layout.delta[0])/2)/2,"Temperature\n(°C)"),(mid(layout.delta),"Prediction Δ"),
            (mid(layout.decision),"Temperature\nInput"),(mid(layout.coverage),"Cov.\n(Test)"),
            (mid(layout.confidence),"Conf.\n(Val.)"),(mid(layout.gain),"MAPE Improv.\n(Test, pp)")]
    for x,s in labels:
        line_spacing = 1.3 if s == "Temperature\nInput" else .94
        _tag(ax.text(x,primary_y,s,ha="center",va="center",multialignment="center",fontsize=heading_size,fontweight="bold",color="#000000",linespacing=line_spacing), "primary-headers")
    _tag(ax.text(mid(layout.delta), -.89, "UseTemp − NoTemp", ha="center", va="center",
                 fontsize=8.5, fontweight="bold", color="#000000"), "prediction-delta-definition")
    if layout.calendar:
        left, right = min(v[0] for v in layout.calendar.values()), max(v[1] for v in layout.calendar.values())
        _tag(ax.text((left+right)/2,primary_y,"Calendar",ha="center",va="center",fontsize=heading_size,fontweight="bold",color="#000000"), "calendar-header")
        names = {"time": "Hour", "weekday": "Weekday", "holiday": "Workday"}
        for key, bounds in layout.calendar.items():
            _tag(ax.text(mid(bounds),secondary_y,names[key],ha="center",va="center",fontsize=9.0,fontweight="bold",color="#000000"), f"calendar-header-{key}")
    for j, label in enumerate(history_labels):
        _tag(ax.text(HIST_X0+(j+.5)*(HIST_X1-HIST_X0)/len(history_labels),secondary_y,label.replace("-", r"\!-\!"),
                     ha="center",va="bottom",fontsize=HISTORY_LABEL_FONTSIZE,color="#46525D"), f"historical-load-header-l{j}")
    if calendar_glyphs and "weekday" in layout.calendar:
        _tag(ax.text(mid(layout.calendar["weekday"]),axis_y,"M T W T F S S",ha="center",va="bottom",fontsize=6.0,color=MUTED), "calendar-axis")
    _tag(ax.plot([FLOW_RIGHT,MATRIX_RIGHT],[rule_y,rule_y], color="#D9DEE3", lw=.75, zorder=0)[0], "header-baseline")


class _FooterBox(AnchoredOffsetbox):
    """Keep each local footer grouped during rendering."""

    def draw(self, renderer):
        renderer.open_group("footer", gid=self.get_gid())
        super().draw(renderer)
        renderer.close_group("footer")


def _layout_footer(fig, ax, layout: MatrixLayout, body_height: float):
    """Wrap independent footer blocks within their owning columns, in points.

    Fonts stay at least 6 pt when the exported figure is scaled to 7.16 inches.
    Only the Sankey block wraps; the two condition notes share a single line.
    """
    fontsize = _annotation_fontsize(fig)
    prop = FontProperties(family="DejaVu Sans", size=fontsize)
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72
    textprops = dict(fontproperties=prop, color="#000000", linespacing=1.15)

    def key(label, color):
        square = DrawingArea(fontsize * .7, fontsize * .7)
        square.add_artist(Rectangle((0, 0), fontsize * .7, fontsize * .7,
                                   facecolor=color, edgecolor="none", alpha=.9))
        return HPacker(children=[square, TextArea(label, textprops=textprops)],
                       align="center", pad=0, sep=fontsize * .35)

    regions = {"sankey": (MATRIX_LEFT+.6, FLOW_RIGHT-.6),
               "features": (RULE_RIGHT+.8, layout.delta[1])}
    if layout.calendar:
        regions["features"] = (RULE_RIGHT+.8,
                               (max(v[1] for v in layout.calendar.values())+layout.decision[0])/2)
    blocks = []
    for name, (left, right) in regions.items():
        width = (right-left) / MATRIX_SPAN * .985 * fig.get_figwidth() * 72
        if name == "sankey":
            keys = [key("UseTemp", USE_FLOW), key("NoTemp", NO_FLOW)]
            key_row = HPacker(children=keys, align="center", pad=0, sep=fontsize * .8)
            key_row.set_figure(fig)
            if key_row.get_window_extent(renderer).width / px_per_pt > width:
                key_row = VPacker(children=keys, align="left", pad=0, sep=fontsize * .25)
            block = key_row
        else:
            note = "Filled regions: satisfying ranges"
            if layout.calendar:
                note += "    Blank: no explicit constraint"
            block = TextArea(note, textprops=textprops)
        block.set_figure(fig)
        blocks.append((name, left, right, block))

    footer_height = max(block.get_window_extent(renderer).height / fig.dpi
                        for _, _, _, block in blocks)
    height = body_height + footer_height + .38
    fig.set_figheight(height)
    ax.set_position([.012, (footer_height+.18)/height, .985, body_height/height])
    artists = []
    for name, left, right, block in blocks:
        artist = _FooterBox(loc="upper left", child=block, pad=0, borderpad=0,
                                   frameon=False, bbox_transform=fig.transFigure,
                                   bbox_to_anchor=(.012+.985*(left-MATRIX_LEFT)/MATRIX_SPAN,
                                                   (footer_height+.06)/height))
        fig.add_artist(_tag(artist, f"footer-{name}"))
        artists.append((artist, left, right))
    return artists


def _check_footer_bounds(fig, artists):
    """Fail export instead of silently clipping or crossing a column boundary."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist, left, right in artists:
        bounds = artist.get_window_extent(renderer)
        region_left = fig.bbox.width * (.012+.985*(left-MATRIX_LEFT)/MATRIX_SPAN)
        region_right = fig.bbox.width * (.012+.985*(right-MATRIX_LEFT)/MATRIX_SPAN)
        if bounds.x0 < region_left-1 or bounds.x1 > region_right+1 or bounds.y0 < 0:
            raise ValueError(f"Footer exceeds its column bounds: {artist.get_gid()}")


def draw_rule_matrix(bundle: Bundle, out_base: Path, *, publication: bool = False,
                     min_coverage: float = .02, min_confidence: float = .60,
                     collapse_low_coverage: bool = True, collapse_low_confidence: bool = True,
                     force_expand: Sequence[int] = (), width_inches: float = DEFAULT_WIDTH_INCHES, dpi: int = 450,
                     show_per_rule_load_labels: bool = True,
                     show_rule_ids: Sequence[int] | None = None,
                     calendar_glyphs: bool = False,
                     hide_unused_calendar_columns: bool = True) -> dict:
    rows = make_display_rows(bundle, min_coverage=min_coverage, min_confidence=min_confidence,
                             collapse_low_coverage=publication and collapse_low_coverage,
                             collapse_low_confidence=publication and collapse_low_confidence,
                             force_expand=force_expand, show_rule_ids=show_rule_ids)
    layout = _make_layout(bundle, hide_unused_calendar_columns=hide_unused_calendar_columns)
    temp_lim=_range(bundle.test.temp_hat_celsius.to_numpy(float))
    mpl.rcParams.update({"font.family":"DejaVu Sans"})
    steps = np.asarray([.72 if row.collapsed else 1.20 for row in rows], dtype=float)
    y_positions = np.r_[0., np.cumsum(steps[:-1])]
    body_height = max(4.8, 1.4+.62*len(rows))
    fig,ax=plt.subplots(figsize=(width_inches,body_height))
    value_fontsize = _annotation_fontsize(fig)
    footer_artists = _layout_footer(fig, ax, layout, body_height)
    ax.set_xlim(MATRIX_LEFT,MATRIX_RIGHT); ax.set_ylim(y_positions[-1]+.54,-1.58); ax.axis("off"); ax.set_facecolor("white")
    for i, y in enumerate(y_positions[:-1]):
        row_y = (y+y_positions[i+1])/2
        _tag(ax.plot([FLOW_RIGHT,MATRIX_RIGHT],[row_y,row_y], color="#E6EAED", lw=.60, zorder=0)[0], "row-separators")
    _tag(ax.plot([FLOW_RIGHT,MATRIX_RIGHT],[y_positions[-1]+.54]*2, color="#E6EAED", lw=.60, zorder=0)[0], "row-separators")
    calendar_left = min((v[0] for v in layout.calendar.values()), default=layout.decision[0])
    calendar_right = max((v[1] for v in layout.calendar.values()), default=layout.delta[1])
    separators = [RULE_RIGHT, (HIST_X1+layout.temp[0])/2, (layout.temp[1]+layout.delta[0])/2]
    if layout.calendar:
        separators += [(layout.delta[1]+calendar_left)/2, (calendar_right+layout.decision[0])/2]
    else:
        separators += [(layout.delta[1]+layout.decision[0])/2]
    separators += [(layout.decision[1]+layout.coverage[0])/2,
                   (layout.coverage[1]+layout.confidence[0])/2,
                   (layout.confidence[1]+layout.gain[0])/2]
    for x in separators:
        _tag(ax.plot([x,x],[-1.52,y_positions[-1]+.54], color="#D8DDE3", lw=.65, zorder=0)[0], "feature-group-separators")
    calendar_bounds = list(layout.calendar.values())
    for left, right in zip(calendar_bounds, calendar_bounds[1:]):
        x = (left[1] + right[0]) / 2
        _tag(ax.plot([x,x],[-1.04,y_positions[-1]+.54], color="#E6EAED", lw=.5, zorder=0)[0], "calendar-column-separators")
    _draw_flow(ax,rows,y_positions,sum(s.validation_first_hit_count for s in bundle.stats))
    _headers(ax,layout,calendar_glyphs=calendar_glyphs,
             history_labels=() if show_per_rule_load_labels else _history_labels(bundle))
    for row_index,(y,row) in enumerate(zip(y_positions,rows)):
        is_default = len(row.rules) == 1 and row.rules[0].is_default
        if row.collapsed:
            first, last = row.rules[0].id, row.rules[-1].id
            condition_right = MATRIX_RIGHT - .5
            condition_left = RULE_RIGHT + .5
            row_top = (y_positions[row_index-1]+y)/2 if row_index else -.55
            row_bottom = ((y+y_positions[row_index+1])/2
                          if row_index+1 < len(rows) else y+.54)
            folded_y = (row_top+row_bottom)/2
            _tag(ax.add_patch(FancyBboxPatch((condition_left,folded_y-.24), condition_right-condition_left,.48,
                                              boxstyle="round,pad=0.015,rounding_size=0.07",
                                              facecolor="#F2F4F5",edgecolor="#D8DDE2",lw=.45,zorder=1)),
                 f"collapsed-r{first}-r{last}")
            _tag(ax.text((condition_left+condition_right)/2,folded_y,f"⋯  {len(row.rules)} rules folded (r{first}–r{last})  ⋯",
                         ha="center",va="center",fontsize=10.5,color="#000000"), f"collapsed-label-r{first}-r{last}")
        elif is_default:
            condition_right = (calendar_right + layout.decision[0]) / 2 - .5
            condition_left = RULE_RIGHT + .5
            _tag(ax.add_patch(FancyBboxPatch((condition_left,y-.29), condition_right-condition_left,.58,
                                              boxstyle="round,pad=0.015,rounding_size=0.07",
                                              facecolor="#F7F8F9",edgecolor="#CCD3D9",lw=.55,zorder=1)),
                 f"default-condition-r{row.rules[0].id}")
            _tag(ax.text(RULE_X,y,f"r{row.rules[0].id}",ha="center",va="center",fontsize=value_fontsize,
                         fontweight="normal",color="#000000"), f"default-rule-id-r{row.rules[0].id}")
            _tag(ax.text((condition_left+condition_right)/2,y,"Default: otherwise — no previous rule matched",ha="center",va="center",
                         fontsize=10.5,color="#000000"), f"default-label-r{row.rules[0].id}")
        else:
            _draw_hist(ax,row,y,bundle,show_per_rule_load_labels=show_per_rule_load_labels)
            _draw_interval(ax,row,y,"temp_fut",*layout.temp,temp_lim,bundle.temp_scale,bundle.temp_mean,bundle,unit=" °C")
            _draw_prediction_delta_quantile(ax,row,y,bundle,*layout.delta)
            if "time" in layout.calendar:
                time_text, time_color = _time_constraint_text(row, bundle)
                _tag(ax.text(sum(layout.calendar["time"])/2,y,time_text,ha="center",va="center",fontsize=9.5,color="#000000"), f"calendar-time-r{row.rules[0].id}")
            if "weekday" in layout.calendar:
                if calendar_glyphs:
                    _draw_discrete(ax,row,y,"cal_weekday_",7,*layout.calendar["weekday"],bundle)
                else:
                    weekday_text, weekday_color = _weekday_constraint_text(row, bundle)
                    _tag(ax.text(sum(layout.calendar["weekday"])/2,y,weekday_text,ha="center",va="center",fontsize=9.5,color="#000000"), f"calendar-weekday-r{row.rules[0].id}")
            if "holiday" in layout.calendar:
                if calendar_glyphs:
                    _draw_discrete(ax,row,y,"cal_is_holiday",2,*layout.calendar["holiday"],bundle)
                else:
                    holiday_text, holiday_color = _holiday_constraint_text(row, bundle)
                    _draw_workday_icon(ax, sum(layout.calendar["holiday"])/2, y,
                                       holiday_text, f"calendar-holiday-r{row.rules[0].id}")
        if not row.collapsed:
            decision=row.stats[0].decision
            _draw_workday_icon(ax, sum(layout.decision)/2, y,
                               "✅" if decision else "❌", f"decision-r{row.rules[0].id}",
                               color=USE if decision else NO, size=18)
            _tag(ax.text(sum(layout.coverage)/2,y,f"{100*row.test_cov:.1f}%",ha="center",va="center",fontsize=value_fontsize,color="#000000"), f"test-coverage-r{row.rules[0].id}")
            _tag(ax.text(sum(layout.confidence)/2,y,f"{row.confidence:.2f}",ha="center",va="center",fontsize=value_fontsize,color="#000000"), f"validation-confidence-r{row.rules[0].id}")
            gain_text = f"{row.gain:+.2f}" if np.isfinite(row.gain) else "—"
            gain_color = POS if np.isfinite(row.gain) and row.gain >= 0 else (NEG if np.isfinite(row.gain) else "#000000")
            _tag(ax.text(sum(layout.gain)/2,y,gain_text,ha="center",va="center",fontsize=value_fontsize+2.0,fontweight="bold",color=gain_color), f"forecast-gain-r{row.rules[0].id}")
    for label in ax.texts:
        if mpl.colors.to_hex(label.get_color()) == "#000000":
            label.set_fontweight("bold")
    _check_footer_bounds(fig, footer_artists)
    out_base.parent.mkdir(parents=True,exist_ok=True)
    # Preserve the requested canvas width and resolution in the PNG output.
    png_path = out_base.with_suffix(".png")
    fig.savefig(png_path, format="png", facecolor="white", dpi=dpi)
    plt.close(fig)
    return {"rows_displayed":len(rows),"collapsed_groups":sum(x.collapsed for x in rows),"output_base":str(out_base),"png_path":str(png_path)}
