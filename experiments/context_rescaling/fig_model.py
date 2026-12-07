"""Schematic and formulation of the single-state (ridge) encoding model, for figures.

``draw_model(fig_region)`` fills a figure region (a SubplotSpec or SubFigure)
with the model structure (inputs and what each tests, transforms, basis,
design, drift correction, ridge fit, outputs and the two test measures) and
the mathematical formulation. Basis curves are drawn from ``DesignSpec``, so
the panel follows the design if it changes. Layout only: nothing is computed
from data.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .convert import SUPERCLUSTERS
from .design import LOG1P_FEATURES, TERRITORY_FEATURES, DesignSpec

INK, INK2 = "0.15", "0.4"
C_KIN, C_STATE, C_TERR, C_DRIFT = "#9ecae1", "#c6dbef", "0.85", "#fdd0a2"
N_KIN = 22


def _box(ax, x, y, w, h, fc, title, body, fs=5.0):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc, ec="0.45", lw=0.5
        )
    )
    ax.text(x + 0.008, y + h - 0.012, title, fontsize=fs + 0.6, fontweight="bold", va="top")
    ax.text(x + 0.008, y + h - 0.065, body, fontsize=fs, va="top", color=INK, linespacing=1.25)


def _arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=5, lw=0.6, color="0.35"))


def _basis_inset(ax, rect, onset: bool, spec: DesignSpec, title: str):
    sub = ax.inset_axes(rect)
    B, lags = spec.basis(onset=onset)
    t = lags / spec.fs
    for j in range(B.shape[1]):
        sub.plot(t, B[:, j] / B.max(), lw=0.7, color=plt.cm.Blues(0.45 + 0.5 * j / B.shape[1]))
    sub.axvline(0, color="0.5", lw=0.4, ls=":")
    sub.set_yticks([])
    lo, hi = spec.onset_window_s if onset else spec.window_s
    sub.set_xticks([lo, 0, hi])
    sub.tick_params(labelsize=4.5, length=1.5, pad=1)
    sub.set_xlabel("lag (s)", fontsize=4.5, labelpad=0.5)
    sub.set_title(title, fontsize=4.8, pad=1.5)
    for s in ("left", "top", "right"):
        sub.spines[s].set_visible(False)


def draw_schematic(ax, spec: DesignSpec | None = None) -> None:
    """Model structure on one axes (0-1 coordinates, axis off)."""
    spec = spec or DesignSpec()
    nb, nbo = spec.n_basis, spec.onset_n_basis
    n_sc = len(SUPERCLUSTERS)
    n_terr = len(TERRITORY_FEATURES)
    cols = {
        "kin": N_KIN * nb,
        "terr": n_terr * nb,
        "level": n_sc - 1,
        "onset": n_sc * nbo,
    }
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.0, 1.0, "Inputs (what each tests)", fontsize=5.6, color=INK2, va="bottom")
    ax.text(0.30, 1.0, "Transform and basis", fontsize=5.6, color=INK2, va="bottom")
    ax.text(0.56, 1.0, "Design and fit", fontsize=5.6, color=INK2, va="bottom")
    ax.text(0.80, 1.0, "Output and scores", fontsize=5.6, color=INK2, va="bottom")

    lw = 0.27
    _box(
        ax,
        0.0,
        0.64,
        lw,
        0.33,
        C_KIN,
        f"Kinematics ({N_KIN} features)",
        "speeds, distances, angles and their\nrates, subject and partner\n"
        "tests: moment-to-moment coupling\nof activity to movement",
    )
    _box(
        ax,
        0.0,
        0.27,
        lw,
        0.34,
        C_STATE,
        f"Behaviour states ({n_sc} superclusters)",
        "31 clusters grouped into\n" + ", ".join(SUPERCLUSTERS) + "\n"
        "level: sustained response in a state\nonset: transient response at entry",
    )
    _box(
        ax,
        0.0,
        0.03,
        lw,
        0.21,
        C_TERR,
        f"Territory ({n_terr} + 1)",
        "nest distances and rates, home/away\ntests: location (confounded with\n"
        "session-level steps; descriptive)",
    )

    tx = 0.30
    ax.text(
        tx,
        0.93,
        f"log1p on {len(LOG1P_FEATURES)} skewed features\n(speeds, turning rates)",
        fontsize=4.8,
        va="top",
        color=INK,
    )
    _basis_inset(ax, [tx, 0.64, 0.22, 0.17], False, spec, f"{nb} raised cosines")
    ax.text(
        tx,
        0.535,
        "level: one-hot, zero lag (asocial = ref.)\nonset: impulse at state entry",
        fontsize=4.8,
        va="top",
        color=INK,
    )
    _basis_inset(ax, [tx, 0.22, 0.22, 0.13], True, spec, f"onsets: {nbo} raised cosines")
    ax.text(
        tx,
        0.13,
        "lag > 0: activity follows behaviour\nterritory: same basis; home: constant",
        fontsize=4.8,
        va="top",
        color=INK,
    )
    for y in (0.80, 0.44, 0.13):
        _arrow(ax, (lw + 0.005, y), (tx - 0.008, y))

    # design matrix as stacked column blocks
    dx, dy, dw, dh = 0.57, 0.40, 0.05, 0.52
    total = sum(cols.values())
    y = dy + dh
    for key, fc, lab in (
        ("kin", C_KIN, "kinematic"),
        ("level", C_STATE, "level"),
        ("onset", C_STATE, "onset"),
        ("terr", C_TERR, "territory"),
    ):
        h = dh * cols[key] / total
        y -= h
        ax.add_patch(plt.Rectangle((dx, y), dw, h, fc=fc, ec="0.45", lw=0.4))
        ax.text(dx + dw + 0.006, y + h / 2, f"{lab} {cols[key]}", fontsize=4.6, va="center")
    ax.text(dx, dy + dh + 0.015, f"X: {total} columns", fontsize=5.0, va="bottom")
    ax.plot([dx - 0.008] * 2, [dy + dh, dy + dh * (1 - (cols["kin"] + 24) / total)], lw=0.6, c=INK)
    ax.text(
        dx - 0.022,
        dy + dh * (1 - (cols["kin"] + 24) / total / 2),
        "behaviour\nblock B",
        fontsize=4.4,
        ha="right",
        va="center",
        rotation=90,
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.555, 0.17),
            0.20,
            0.17,
            boxstyle="round,pad=0.006,rounding_size=0.01",
            fc=C_DRIFT,
            ec="0.45",
            lw=0.5,
        )
    )
    ax.text(
        0.562,
        0.325,
        "Drift correction (both tests)\nper session, X and y projected off\n"
        "1 + raised cosines every 30 s;\nhome constant dropped",
        fontsize=4.6,
        va="top",
    )
    ax.text(
        0.557,
        0.12,
        "Ridge per population (22)\nand phase; penalty \u03b1 by\n"
        "leave-one-day-out on training days",
        fontsize=4.8,
        va="top",
        fontweight="bold",
    )
    _arrow(ax, (0.525, 0.56), (0.565, 0.56))
    _arrow(ax, (0.525, 0.30), (0.553, 0.30))

    ox = 0.80
    ax.text(
        ox,
        0.94,
        "\u0177(t): one population's \u0394F/F,\nz-scored per mouse and day\n"
        "(Esr1+ jRCaMP1b or Esr1\u2212 GCaMP6f)",
        fontsize=4.8,
        va="top",
    )
    ax.text(
        ox,
        0.72,
        "Held-out R² (leave-one-day-out;\n3 days \u00d7 6 sessions per phase)",
        fontsize=4.8,
        va="top",
    )
    ax.text(
        ox,
        0.55,
        "Main test: transfer loss\npre filters predicting post days\n(and post predicting pre)",
        fontsize=4.8,
        va="top",
        color="#08519c",
    )
    ax.text(
        ox,
        0.34,
        "Second test: behaviour-only\nvariance of block B on a pooled\n"
        "behaviour mix, post \u2212 pre",
        fontsize=4.8,
        va="top",
        color="#08519c",
    )
    ax.text(
        ox,
        0.13,
        "Per mouse: mean over included\npopulations; GDX vs sham",
        fontsize=4.8,
        va="top",
    )
    _arrow(ax, (0.76, 0.70), (ox - 0.008, 0.70))


EQUATIONS = (
    (
        r"$y_q(t) = c_q + \Sigma_{f,j}\, w_{fj}\,(b_j \ast x_f)(t)"
        r" + \Sigma_{g \neq \mathrm{asocial}}\, v_{g}\,\mathbf{1}[S(t)=g]"
        r" + \Sigma_{g,j}\, u_{gj}\,(b^{o}_j \ast o_g)(t) + \beta\,h + \varepsilon_q(t)$",
        "model for population q; f: 22 kinematic + 4 territory features; S(t): supercluster;"
        " o_g: entry impulses; h: home",
    ),
    (
        r"$(b \ast x)(t) = \Sigma_{\tau}\, b(\tau)\,x(t-\tau),\quad"
        r"b_j(\tau) = \frac{1}{2}\left[1 + \cos\left(\pi\,"
        r"\frac{\tau - \mu_j}{2\Delta}\right)\right]\ \mathrm{for}\ |\tau-\mu_j| < 2\Delta$",
        "\u03c4 from \u22121 to +2 s (onsets \u22120.5 to +1.5 s); centres \u03bc_j spaced"
        " \u0394, inside the window; unit-norm columns",
    ),
    (
        r"$\hat{\mathbf{w}} = \mathrm{argmin}_{\mathbf{w}}\ \|\mathbf{y} - c - X\mathbf{w}\|^2"
        r" + \alpha\, n\, \Sigma_k\, \sigma_k^2 w_k^2$",
        "ridge on standardised columns (\u03c3_k: training SD); \u03b1 chosen by leave-one-day-out"
        " within the training days",
    ),
    (
        r"$X \leftarrow (I - P_Z)\,X,\quad \mathbf{y} \leftarrow (I - P_Z)\,\mathbf{y},\quad"
        r"Z = [\mathbf{1},\ \mathrm{raised\ cosines\ every\ 30\ s}]$",
        "drift correction, per session (the model used for both tests)",
    ),
    (
        r"$\mathrm{TL} = \frac{1}{2}\,[\,R^2(\mathrm{post}|\mathrm{post})"
        r" - R^2(\mathrm{post}|\mathrm{pre}) + R^2(\mathrm{pre}|\mathrm{pre})"
        r" - R^2(\mathrm{pre}|\mathrm{post})\,]$",
        "main test; R\u00b2(a | b): held-out R\u00b2 on phase a of filters fitted on two days"
        " of phase b",
    ),
    (
        r"$u_B = \sigma_y^{-2}\ \mathrm{mean}_{i<j}\ "
        r"\hat{\mathbf{w}}_{i,B}^{\top}\,S_{B|R}\,\hat{\mathbf{w}}_{j,B},\qquad"
        r"\Delta U = u_B^{\mathrm{post}} - u_B^{\mathrm{pre}}$",
        "second test; S(B | R): covariance of block B given the other columns, pooled over"
        " both phases; i, j: days",
    ),
    (
        r"$\Delta = \overline{m}_{\mathrm{GDX}} - \overline{m}_{\mathrm{sham}},\quad"
        r"\mathrm{exact\ Welch\ permutation\ over\ 210\ labellings}$",
        "n = mice (6 GDX, 4 sham); main test one-sided; second test only if the main test is"
        " significant",
    ),
)


def draw_equations(ax) -> None:
    """Mathematical formulation on one axes (axis off)."""
    ax.set_axis_off()
    n = len(EQUATIONS)
    for i, (eq, gloss) in enumerate(EQUATIONS):
        y = 1.0 - i / n
        ax.text(0.0, y, f"({i + 1})", fontsize=5.5, va="top", color=INK2)
        ax.text(0.045, y + 0.01, eq, fontsize=6.0, va="top")
        ax.text(0.045, y - 0.082, gloss, fontsize=4.7, va="top", color=INK2)
