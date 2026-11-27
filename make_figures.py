"""
make_figures.py — generates every figure and the animation for the project.

    python make_figures.py            # all figures  (~1-2 min)
    python make_figures.py --no-anim  # skip the mp4

Output goes to ./figures/.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib import animation

import lorenz as L

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- style ----
BG, PANEL = "#0d0d0d", "#1a1a19"
INK, INK2, GRID = "#f0efec", "#c3c2b7", "#383835"
BLUE, ORANGE, AQUA, YELLOW = "#3987e5", "#d95926", "#199e70", "#c98500"
# single-hue sequential ramp (dark -> light on a dark surface)
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#104281", "#256abf", "#3987e5", "#6da7ec", "#cde2fb", "#ffffff"])

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.labelsize": 11, "font.size": 10,
    "legend.frameon": False, "lines.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False,
})
P = dict(sigma=L.SIGMA, rho=L.RHO, beta=L.BETA)
S0 = np.array([1.0, 1.0, 1.0])


def style3d(ax):
    ax.set_facecolor(BG)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0, 0, 0, 0))
        a._axinfo["grid"]["color"] = GRID
        a.label.set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


# ---------------------------------------------------- 1. strange attractor --
def fig_attractor():
    t, tr = L.integrate(S0, 100, dt=0.005, transient=20)
    speed = np.linalg.norm(L.rhs(tr), axis=1)
    seg = np.stack([tr[:-1], tr[1:]], axis=1)

    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_axes([0.0, 0.05, 0.58, 0.9], projection="3d")
    lc = Line3DCollection(seg, cmap=BLUES, linewidth=0.35, alpha=0.9)
    lc.set_array(speed[:-1])
    ax.add_collection(lc)
    for fp in L.fixed_points(**P):
        ax.scatter(*fp, color=ORANGE, s=30, depthshade=False, zorder=5)
    ax.set_xlim(-20, 20); ax.set_ylim(-27, 27); ax.set_zlim(0, 50)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.view_init(elev=18, azim=-55)
    style3d(ax)
    ax.set_title("Lorenz attractor  (σ=10, ρ=28, β=8/3)", color=INK, pad=0)
    cax = fig.add_axes([0.585, 0.25, 0.012, 0.5])
    cb = fig.colorbar(lc, cax=cax)
    cb.set_label("phase-space speed |f(x)|", color=INK2)
    cb.ax.tick_params(colors=INK2); cb.outline.set_edgecolor(GRID)

    # three 2-D projections
    gs = fig.add_gridspec(3, 1, left=0.70, right=0.98, hspace=0.55)
    for k, (i, j, lab) in enumerate([(0, 2, "x–z"), (1, 2, "y–z"), (0, 1, "x–y")]):
        a = fig.add_subplot(gs[k, 0])
        a.plot(tr[:, i], tr[:, j], color=BLUE, lw=0.25, alpha=0.8)
        for fp in L.fixed_points(**P):
            a.plot(fp[i], fp[j], "o", color=ORANGE, ms=4)
        a.set_xlabel("xyz"[i]); a.set_ylabel("xyz"[j])
        a.set_title(f"projection {lab}", fontsize=10, color=INK2, loc="left")
    fig.text(0.70, 0.0, "orange dots: fixed points  O, C+, C−", color=INK2, fontsize=9)
    save(fig, "01_attractor.png")


# ------------------------------------------- 2. sensitivity (butterfly) -----
def fig_butterfly():
    delta = 1e-8
    s_att = L.integrate(S0, 0, 0.01, transient=30)[1][-1]   # a point ON the attractor
    t, a, b, d = L.separation(s_att, delta=delta, t_max=40, dt=0.005, **P)

    fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                            gridspec_kw=dict(height_ratios=[1, 1, 1.2], hspace=0.15))
    axs[0].plot(t, a[:, 0], color=BLUE, lw=1.1, label="x₀ (on the attractor)")
    axs[0].plot(t, b[:, 0], color=ORANGE, lw=1.1, ls="--", label="x₀ + 10⁻⁸ in x")
    axs[0].set_ylabel("x(t)")
    axs[0].legend(loc="upper left", ncol=2)
    axs[0].set_title("Two trajectories starting 10⁻⁸ apart", loc="left")

    axs[1].plot(t, a[:, 0] - b[:, 0], color=INK2, lw=0.9)
    axs[1].set_ylabel("Δx(t)")

    # exponential-growth fit on the linear regime
    lam_ref = 0.9056
    mask = (d < 1e-1) & (t < np.argmax(d > 1e-1) * (t[1] - t[0]))
    slope, icpt = np.polyfit(t[mask], np.log(d[mask]), 1)
    axs[2].semilogy(t, d, color=AQUA, lw=1.0, label="|δ(t)|")
    tt = t[t < t[mask][-1] + 3]
    axs[2].semilogy(tt, np.exp(icpt + slope * tt), color=YELLOW, lw=1.6, ls="--",
                    label=f"fit  ∝ e^(λt),  λ ≈ {slope:.2f}")
    axs[2].axhline(L.integrate(S0, 200, 0.01, 20)[1].std(0).sum(), color=GRID, lw=1)
    axs[2].text(1, 30, "saturation at attractor size", color=INK2, fontsize=9)
    axs[2].set_ylabel("separation |δ(t)|"); axs[2].set_xlabel("time t")
    axs[2].legend(loc="lower right")
    t_pred = np.log(1 / delta) / lam_ref
    for ax in axs:
        ax.axvline(t_pred, color=ORANGE, lw=0.8, alpha=0.6)
    axs[1].text(t_pred - 0.4, axs[1].get_ylim()[1] * 0.85,
                f"predictability horizon\nln(1/δ)/λ₁ ≈ {t_pred:.0f}",
                color=ORANGE, fontsize=9, va="top", ha="right")
    save(fig, "02_butterfly_effect.png")
    return slope


# ------------------------------------------------- 3. Lyapunov spectrum -----
def fig_lyapunov():
    lams, ht, hl = L.lyapunov_spectrum(S0, t_max=1000, dt=0.01, **P)
    dky = L.kaplan_yorke_dimension(lams)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(wspace=0.25))
    names = ["λ₁", "λ₂", "λ₃"]
    for k, c in enumerate([BLUE, ORANGE, AQUA]):
        ax = axs[0] if k < 2 else axs[1]
        ax.semilogx(ht, hl[:, k], color=c, lw=1.5, label=f"{names[k]} → {lams[k]:+.4f}")
        ax.annotate(f"{names[k]} = {lams[k]:+.3f}", (ht[-1], hl[-1, k]),
                    xytext=(-8, 8), textcoords="offset points", ha="right", color=INK)
    axs[0].axhline(0, color=INK2, lw=0.6)
    axs[0].set_title("Convergence of λ₁, λ₂ (Benettin / QR method)", loc="left")
    axs[1].axhline(-(L.SIGMA + 1 + L.BETA) - lams[0] - lams[1], color=YELLOW,
                   ls="--", lw=1, label="−(σ+1+β) − λ₁ − λ₂  (trace check)")
    axs[1].set_title("Convergence of λ₃", loc="left")
    for ax in axs:
        ax.set_xlabel("integration time t"); ax.set_ylabel("running estimate")
        ax.legend(loc="lower right" if ax is axs[0] else "upper right")
    fig.suptitle(f"Lyapunov spectrum   Σλ = {lams.sum():.3f}  (exact −13.667)    "
                 f"Kaplan–Yorke dimension D_KY = {dky:.3f}", color=INK, y=1.02)
    save(fig, "03_lyapunov_spectrum.png")
    return lams, dky


# ------------------------------------- 4. linear stability of fixed points --
def fig_stability():
    rhos = np.linspace(0.01, 40, 800)
    re_O, re_C = [], []
    for r in rhos:
        re_O.append(np.linalg.eigvals(L.jacobian(np.zeros(3), rho=r)).real.max())
        re_C.append(np.linalg.eigvals(L.jacobian(L.fixed_points(rho=r)[1], rho=r)).real.max()
                    if r > 1 else np.nan)
    rh = L.hopf_rho()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.plot(rhos, re_O, color=BLUE, lw=2, label="origin O")
    ax.plot(rhos, re_C, color=ORANGE, lw=2, label="C± (symmetric pair)")
    for x, txt in [(1, "ρ = 1\npitchfork:\nO loses stability,\nC± are born"),
                   (13.926, "ρ ≈ 13.93\nhomoclinic\nexplosion"),
                   ]:
        ax.axvline(x, color=GRID, lw=1, ls="--")
        ax.text(x + 0.3, 3.4, txt, fontsize=8, color=INK2, va="top")
    ax.axvline(24.06, color=GRID, lw=1, ls="--"); ax.axvline(rh, color=GRID, lw=1, ls="--")
    ax.text(23.8, 3.4, "ρ ≈ 24.06\nchaotic attractor\nappears", fontsize=8, color=INK2, va="top", ha="right")
    ax.text(rh + 0.3, 3.4, f"ρ_H = {rh:.2f}\nsubcritical Hopf:\nC± lose stability", fontsize=8, color=INK2, va="top")
    ax.axvspan(24.06, rh, color=YELLOW, alpha=0.08)
    ax.text((24.06 + rh) / 2, -2.6, "bistable", ha="center", color=YELLOW, fontsize=8)
    ax.set_ylim(-3, 3.6)
    ax.set_xlabel("ρ"); ax.set_ylabel("max Re(eigenvalue of Jacobian)")
    ax.set_title("Linear stability of the fixed points (σ=10, β=8/3)", loc="left")
    ax.legend(loc="lower right")
    save(fig, "04_fixed_point_stability.png")


# --------------------------------- 5. bifurcation diagram + λ1(ρ) ----------
def fig_bifurcation():
    rhos = np.linspace(1, 250, 1500)
    s0 = np.tile([1.0, 1.0, 1.0], (rhos.size, 1)) + 1e-3 * np.random.default_rng(0).standard_normal((rhos.size, 3))
    _, tr = L.integrate(s0, 60, dt=0.005, transient=60, rho=rhos)
    peaks = L.z_maxima(tr[..., 2])
    lam1, _, _ = L.lyapunov_spectrum(s0[::3], t_max=150, dt=0.01, transient=30,
                                     record=False, rho=rhos[::3])

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2, 1], hspace=0.08))
    for r, pk in zip(rhos, peaks):
        if pk.size:
            a1.plot(np.full(pk.size, r), pk, ",", color=BLUE, alpha=0.5)
    a1.set_ylabel("local maxima of z(t)")
    a1.set_title("Bifurcation diagram: route to chaos as ρ increases", loc="left")
    a1.set_ylim(0, 360)
    a1.axvline(L.hopf_rho(), color=GRID, lw=0.8, ls="--")
    a1.text(3, 340, "stable C±\n(spiral sinks)", color=INK2, fontsize=8, va="top")
    a1.text(L.hopf_rho() + 1, 340, "ρ_H ≈ 24.74:\nchaos sets in", color=INK2, fontsize=8, va="top")
    for lo, hi, txt in [(99.0, 100.8, "window\n≈ 99.5"),
                        (145.5, 166.0, "periodic window\nperiod-doubling cascade\n→ chaos at ρ ≈ 166"),
                        (214.4, 250, "single stable\nperiodic orbit")]:
        a1.axvspan(lo, hi, color=YELLOW, alpha=0.10, lw=0)
        a2.axvspan(lo, hi, color=YELLOW, alpha=0.10, lw=0)
        a1.text(lo + 1, 340, txt, color=YELLOW, fontsize=8, va="top")
    a2.axhline(0, color=INK2, lw=0.8)
    a2.plot(rhos[::3], lam1[:, 0], color=ORANGE, lw=1)
    a2.fill_between(rhos[::3], 0, lam1[:, 0], where=lam1[:, 0] > 0.01,
                    color=ORANGE, alpha=0.2, label="λ₁ > 0  → chaos")
    a2.set_ylabel("largest Lyapunov λ₁"); a2.set_xlabel("ρ")
    a2.legend(loc="upper right")
    a2.set_xlim(rhos[0], rhos[-1])
    save(fig, "05_bifurcation_diagram.png")


# ------------------------------------------------------ 6. Lorenz map -------
def fig_lorenz_map():
    _, tr = L.integrate(S0, 2000, dt=0.005, transient=20)
    zm = L.z_maxima(tr[:, 2])[0]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot(zm[:-1], zm[1:], ".", color=BLUE, ms=2)
    lo, hi = zm.min() - 1, zm.max() + 1
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--", label="$z_{n+1} = z_n$")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("$z_n$  (n-th maximum)"); ax.set_ylabel("$z_{n+1}$")
    ax.set_title("Lorenz return map (1963)", loc="left")
    ax.text(lo + 0.6, hi - 1.8, f"{zm.size} maxima.\nSlope |f′| > 1 everywhere ⇒\n"
            "every periodic orbit unstable", color=INK2, fontsize=9, va="top")
    ax.legend(loc="lower center")
    save(fig, "06_lorenz_map.png")


# --------------------------------------- 7. animation: cloud of 2000 points --
def anim_ensemble(n=3000, frames=600, dt=0.005, steps_per_frame=10):
    rng = np.random.default_rng(1)
    _, base = L.integrate(S0, 0, transient=20)
    cloud = base[-1] + 1e-5 * rng.standard_normal((n, 3))
    _, bg = L.integrate(base[-1], 60, dt=0.01)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.set_box_aspect(None, zoom=1.35)
    style3d(ax)
    ax.plot(*bg.T, color="#6b6a64", lw=0.3, alpha=0.5)
    sc = ax.scatter(*cloud.T, s=3, c=np.linspace(0, 1, n), cmap="plasma", depthshade=False)
    ax.set_xlim(-20, 20); ax.set_ylim(-27, 27); ax.set_zlim(0, 50)
    ax.set_axis_off()
    title = fig.text(0.04, 0.95, "", color=INK, fontsize=13, family="monospace")
    fig.text(0.04, 0.915, f"{n} initial conditions inside a ball of radius 10⁻⁵ — colour = initial index",
             color=INK2, fontsize=10)

    state = {"s": cloud, "t": 0.0}

    def update(f):
        for _ in range(steps_per_frame):
            state["s"] = L.rk4_step(state["s"], dt)
        state["t"] += dt * steps_per_frame
        sc._offsets3d = tuple(state["s"].T)
        spread = state["s"].std(0).sum()
        title.set_text(f"t = {state['t']:5.2f}    spread = {spread:9.2e}")
        ax.view_init(elev=20, azim=-60 + 0.2 * f)
        return sc, title

    ani = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    ani.save(OUT / "07_ensemble_spreading.mp4", writer=animation.FFMpegWriter(fps=30, bitrate=4000), dpi=120)
    plt.close(fig)
    print("  wrote 07_ensemble_spreading.mp4")


if __name__ == "__main__":
    print("Generating figures in", OUT)
    fig_attractor()
    lam_fit = fig_butterfly()
    lams, dky = fig_lyapunov()
    fig_stability()
    fig_bifurcation()
    fig_lorenz_map()
    if "--no-anim" not in sys.argv:
        anim_ensemble()
    print(f"\nλ from separation fit : {lam_fit:.3f}")
    print(f"Lyapunov spectrum      : {np.round(lams, 4)}")
    print(f"Kaplan–Yorke dimension : {dky:.4f}")
