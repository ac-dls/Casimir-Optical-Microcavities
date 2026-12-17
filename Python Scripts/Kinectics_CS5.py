"""
Kinetics_CS5.py  -  photoswitching kinetics inside the Casimir cavity, and how gap drift biases a measured rate

WHAT IS SIMULATED HERE
 1. Optical (weak-coupling) cavity effect on the photoreaction. Module 4 showed realistic concentrations are in WEAK
    coupling, so molecular photophysics (quantum yields) is taken as UNCHANGED; the cavity only changes how much
    light the molecules absorb. Absorption by merocyanine (MC) alone, from the transfer-matrix field:
        A_MC = A_gap * Im(eps_MC) / Im(eps_gap)
    compared with the SAME solution layer (same L, same incident light) without mirrors:  glass | layer | water.
    Enhancement factor  eta(lambda) = A_MC(cavity) / A_MC(open layer).
 2. Ring-closing photoreaction MC -> SP under visible light, with thermal exchange (Hammarson et al., J. Phys. Chem. B
    117, 13561 (2013), doi:10.1021/jp408781p, water-soluble spiropyran 1, pH 7, 25 C):
        Phi_c (MC->SP, 503 nm) = 4.4 %,  k_c,th (MC->SP) = 5.1e-3 min^-1,  k_o,th (SP->MC) = 3.5e-3 min^-1
    MC fraction x(t):  dx/dt = - Phi_c * F * A_MC(x, L) / (c N_A L)  -  k_c,th x  +  k_o,th (1 - x)
    F = photon flux (photons m^-2 s^-1) of the excitation light;  c N_A L = molecules per unit area in the gap.
    A_MC depends on x and on the gap L, so it is recomputed at every step (inner filter + cavity are both included).
 3. Gap drift during the measurement. Main scenario: EVAPORATION raises the salt, [KBr](t) = [KBr]_0 / (1 - e t),
    and the gap follows the module-3 equilibrium L_eq([KBr]) -- the gap shrinks while the reaction runs.
    Optional extra linear drift (--drift-nm-min, e.g. photothermal or light-pressure). Thermal jitter sigma_L from
    module 3 is added frame by frame. Spectrally it is minor (module 4), but for a kinetic readout it is NOT: the
    trap relaxation time (lubrication drag / trap stiffness) is ~1 s for a micron flake, comparable to a frame, so each
    frame sees a fresh random gap. Check [8] quantifies this noise separately from the drift bias.
 4. Readout and the bias test. Reflectance frames every dt_frame with noise sigma_R.
    (a) Single-wavelength analysis (what is usually done): x_app = (R - R[x=0]) / (R[x=1] - R[x=0]) using a
        calibration at the INITIAL gap, then a single-exponential fit -> k_apparent.
    (b) Gap-aware analysis: at each frame fit BOTH x and L to a multi-wavelength spectrum with the transfer-matrix
        model (scipy least_squares), then the same exponential fit -> k_recovered.
  
"""
# Libraries and important values again

import sys
import argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import Optics_CS4 as O                 # step 2: optics (imports Electrostatics_CS1 for the gold reader)

OUTPUT_DIR, DATA_DIR = HERE / "Casimir Images", HERE / "Casimir Data"
N_A, H_PLANCK, C_LIGHT = 6.02214076e23, 6.62607015e-34, 2.99792458e8
# Hammarson et al. 2013, compound 1 (pH 7, 25 C)
PHI_C = 0.044                      # MC -> SP photochemical quantum yield (503 nm)
K_C_TH = 5.1e-3 / 60.0             # s^-1, thermal MC -> SP
K_O_TH = 3.5e-3 / 60.0             # s^-1, thermal SP -> MC
LAW_CODE = {"const_sigma": 0, "zeta_log": 1, "hoskova_fit": 2}

# Optics helpers

def build_cavity(gold_top, gold_bottom, mc):
    gt = O.GoldTable(gold_top)
    gb_path = gold_bottom or ("Olmon-ev.csv" if (HERE / "Olmon-ev.csv").exists() else gold_top)
    return O.CavityOptics(gt, O.GoldTable(gb_path), O.Photoswitch(mc=mc))

def mc_share(cav, lam, conc, x):
    """Im(eps_MC)/Im(eps_gap): the fraction of the gap absorption that is due to merocyanine."""
    nb = O.n_water(lam)
    e_mc = O.Photoswitch.lorentz(lam, cav.sw.mc, x * conc, nb)
    e_gap = cav.sw.eps_gap(lam, conc, x)
    return np.imag(e_mc) / np.maximum(np.imag(e_gap), 1e-300)

def absorbed_mc_cavity(cav, lam, L, conc, x):
    lam = np.atleast_1d(np.asarray(lam, float))
    res = cav.spectra(lam, L, conc, x)
    return res["A_gap"] * mc_share(cav, lam, conc, x)

def absorbed_mc_open(cav, lam, L, conc, x):
    """Same solution layer, same incident light, no mirrors: glass | layer (L) | water."""
    lam = np.atleast_1d(np.asarray(lam, float))
    eg = cav.sw.eps_gap(lam, conc, x)
    res = O.tmm_normal(lam, [O.n_silica(lam), np.sqrt(eg), O.n_water(lam)], [L])
    return res["A"][0] * mc_share(cav, lam, conc, x)

def photon_flux(irr_mW_cm2, lam_nm):
    return irr_mW_cm2 * 10.0 / (H_PLANCK * C_LIGHT / (lam_nm * 1e-9))      # 1 mW/cm^2 = 10 W/m^2

# Module-3 link

def load_equilibrium(law):
    p = DATA_DIR / "equilibrium_vs_salt.csv"
    if not p.exists():
        raise SystemExit("Missing 'Casimir Data/equilibrium_vs_salt.csv': run DoubleLayer_CS3.py first, dude")
    d = np.genfromtxt(p, delimiter=",", skip_header=1)
    d = d[d[:, 0] == LAW_CODE[law]]
    ok = np.isfinite(d[:, 6])
    return d[ok, 1], d[ok, 6], d[ok, 7]          # kbr, L_eq, sd

class GapModel:
    """L(t) from evaporation-driven salt increase (module-3 equilibrium) plus optional linear drift"""
    def __init__(self, kbr, Leq, sd, kbr0, evap_pct_min, drift_nm_min):
        self.kbr, self.Leq, self.sd = kbr, Leq, sd
        self.kbr0, self.e, self.drift = kbr0, evap_pct_min / 100.0 / 60.0, drift_nm_min / 60.0
    def salt(self, t):
        return self.kbr0 / np.maximum(1.0 - self.e * t, 0.2)
    def L(self, t):
        return np.interp(np.log(self.salt(t)), np.log(self.kbr), self.Leq) + self.drift * t
    def sigma(self, t):
        return np.interp(np.log(self.salt(t)), np.log(self.kbr), self.sd)

# Kinetics start here

def simulate(cav, gap, lam_exc, irr, conc, t_end, x0=1.0, cavity=True, n_steps=4000):
    """Integrate x(t) with classical RK4 (A_MC re-evaluated at every stage)"""
    F = photon_flux(irr, lam_exc)
    n_mol = conc * 1000.0 * N_A                                 # molecules per m^3
    absorb = absorbed_mc_cavity if cavity else absorbed_mc_open
    def rhs(t, x):
        L = gap.L(t)
        A = absorb(cav, lam_exc, L, conc, min(max(x, 1e-9), 1.0))[0] if irr > 0 else 0.0
        return -PHI_C * F * A / (n_mol * L * 1e-9) - K_C_TH * x + K_O_TH * (1.0 - x)
    t = np.linspace(0.0, t_end, n_steps + 1); h = t[1] - t[0]
    x = np.empty_like(t); x[0] = x0
    for i in range(n_steps):
        k1 = rhs(t[i], x[i]); k2 = rhs(t[i] + h / 2, x[i] + h * k1 / 2)
        k3 = rhs(t[i] + h / 2, x[i] + h * k2 / 2); k4 = rhs(t[i] + h, x[i] + h * k3)
        x[i + 1] = x[i] + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return t, x

def fit_exponential(t, x):
    from scipy.optimize import curve_fit
    f = lambda t, xinf, dx, k: xinf + dx * np.exp(-k * t)
    k0 = 1.0 / max(t[np.argmin(np.abs(x - (x[0] + x[-1]) / 2))], t[1])
    p, _ = curve_fit(f, t, x, p0=(x[-1], x[0] - x[-1], k0), maxfev=20000)
    return p[2]

# Readout and analyses

def readout(cav, gap, t, x, conc, lam_probe, sigma_R, rng, jitter=True):
    L = gap.L(t) + (rng.normal(0, 1, t.size) * gap.sigma(t) if jitter else 0.0)
    R = np.array([cav.spectra(lam_probe, Li, conc, xi)["R"] for Li, xi in zip(L, x)])
    return R + rng.normal(0, sigma_R, R.shape), L

def single_wavelength_x(cav, R1, L0, conc, lam1):
    r0 = cav.spectra(np.array([lam1]), L0, conc, 0.0)["R"][0]
    r1 = cav.spectra(np.array([lam1]), L0, conc, 1.0)["R"][0]
    return (R1 - r0) / (r1 - r0)

def gap_aware_x(cav, R, lam_probe, conc, L_start):
    from scipy.optimize import least_squares
    xs, Ls, guess = [], [], np.array([1.0, L_start])
    for row in R:
        res = least_squares(lambda p: cav.spectra(lam_probe, p[1], conc, p[0])["R"] - row, guess,
                            bounds=([-0.2, L_start - 60.0], [1.2, L_start + 60.0]), x_scale=[0.1, 1.0])
        guess = res.x; xs.append(res.x[0]); Ls.append(res.x[1])
    return np.array(xs), np.array(Ls)

def best_probe(cav, L0, conc, lam=np.arange(450.0, 750.0, 1.0)):
    """Single probe wavelength with the largest chemical contrast |R(x=1) - R(x=0)| at the initial gap"""
    d = np.abs(cav.spectra(lam, L0, conc, 1.0)["R"] - cav.spectra(lam, L0, conc, 0.0)["R"])
    return lam[np.argmax(d)]

# Generating the result iimages

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})
    return plt

def _letters(axes):
    for ax, l in zip(axes, "abcd"):
        ax.text(-0.2, 1.08, l, transform=ax.transAxes, fontweight="bold", fontsize=9)

def fig_enhancement(cav, L0, conc, kbr, Leq, outdir):
    plt = _style()
    lam = np.arange(420.0, 800.0, 1.0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    Ac, Ao = absorbed_mc_cavity(cav, lam, L0, conc, 1.0), absorbed_mc_open(cav, lam, L0, conc, 1.0)
    a.plot(lam, 100 * Ac, color="#B8860B", lw=1.5, label=f"in the cavity (L = {L0:.0f} nm)")
    a.plot(lam, 100 * Ao, color="0.4", lw=1.5, ls="--", label="same layer, no mirrors")
    a2 = a.twinx(); a2.plot(lam, Ac / Ao, color="#08519c", lw=1.0, ls=":")
    a2.set_ylabel("enhancement η", color="#08519c"); a2.tick_params(axis="y", colors="#08519c")
    a2.spines["right"].set_visible(True); a2.spines["top"].set_visible(False)
    a.set_xlabel("excitation wavelength (nm)"); a.set_ylabel("light absorbed by MC (%)")
    a.set_title(f"Cavity vs open layer ({1e3 * conc:g} mM MC)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    sel = (kbr > 0.1) & (kbr < 1.0)
    K, Lm = kbr[sel], Leq[sel]
    eta = np.array([absorbed_mc_cavity(cav, lam, Li, conc, 1.0) / absorbed_mc_open(cav, lam, Li, conc, 1.0) for Li in Lm])
    im = b.pcolormesh(lam, K, eta, shading="auto", cmap="viridis")
    from matplotlib.ticker import NullFormatter
    b.set_yscale("log"); b.set_yticks([0.1, 0.2, 0.5]); b.set_yticklabels(["0.1", "0.2", "0.5"])
    b.yaxis.set_minor_formatter(NullFormatter())
    b.axvline(cav.sw.mc[0], color="w", ls="--", lw=0.8)
    b.set_xlabel("excitation wavelength (nm)"); b.set_ylabel("[KBr] (mM)")
    b.set_title("Salt picks the gap, the gap picks the colour")
    fig.colorbar(im, ax=b, label="enhancement η")
    _letters((a, b)); fig.subplots_adjust(wspace=0.55)
    p = Path(outdir) / "13_cavity_enhancement.png"; fig.savefig(p); plt.close(fig); return p

def fig_kinetics(runs, outdir):
    plt = _style()
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for lab, (t, x, col, ls) in runs.items():
        ax.plot(t / 60.0, x, color=col, ls=ls, lw=1.5, label=lab)
    ax.set_xlabel("time (min)"); ax.set_ylabel("merocyanine fraction x")
    ax.set_title("Ring closing: cavity vs open layer"); ax.legend(loc="center right")
    p = Path(outdir) / "14_kinetics_cavity_vs_open.png"; fig.savefig(p); plt.close(fig); return p

def fig_bias(drift, jit, evap, sigL, scan, outdir):
    plt = _style()
    fig, (a, c, b) = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, run, ttl in ((a, drift, f"Drift, {evap:g} %/min"),
                         (c, jit, f"Gap noise, {sigL:.1f} nm")):
        t, x_true, x_app, x_rec = run[0], run[1], run[2], run[3]
        ax.plot(t / 60, x_app, ".", ms=2, color="#d95f02", alpha=0.6, label="single wavelength")
        ax.plot(t / 60, x_rec, ".", ms=2, color="#08519c", alpha=0.6, label="gap-aware fit")
        ax.plot(t / 60, x_true, color="k", lw=1.2, label="true")
        ax.set_xlabel("time (min)"); ax.set_title(ttl)
        lo, hi = np.nanpercentile(x_app, [1, 99])
        ax.set_ylim(min(-0.15, lo - 0.1), max(1.15, hi + 0.1))
    a.set_ylabel("merocyanine fraction x"); a.legend(loc="upper right")
    ev = scan["evap"]
    b.plot(ev, scan["app"], "o-", color="#d95f02", ms=3, lw=1.2, label="single wavelength")
    b.plot(ev, scan["rec"], "s-", color="#08519c", ms=3, lw=1.2, label="gap-aware fit")
    b.axhline(1.0, color="0.5", lw=0.8, ls=":")
    b.set_xlabel("evaporation rate (% volume per min)"); b.set_ylabel(r"$k_{measured} / k_{true}$")
    b.set_title("Rate bias vs drift"); b.legend(loc="center right")
    _letters((a, c, b)); fig.subplots_adjust(wspace=0.45)
    p = Path(outdir) / "15_drift_bias.png"; fig.savefig(p); plt.close(fig); return p

# Main
def main():
    ap = argparse.ArgumentParser(description="Photoswitch kinetics in the Casimir cavity and drift bias")
    ap.add_argument("--gold-top", default="Olmon-sc.csv"); ap.add_argument("--gold-bottom", default=None)
    ap.add_argument("--conc", type=float, default=0.05, help="photoswitch concentration (M)")
    ap.add_argument("--mc-lambda", type=float, default=512.0); ap.add_argument("-mc-eps", type=float, default=4.5e4)
    ap.add_argument("--fwhm", type=float, default=0.35)
    ap.add_argument("--irradiance", type=float, default=1.0, help="excitation irradiance (mW/cm^2)")
    ap.add_argument("--lam-exc", type=float, default=None, help="excitation wavelength (nm), default = MC band")
    ap.add_argument("--law", default="zeta_log", choices=list(LAW_CODE))
    ap.add_argument("--evap", type=float, default=0.5, help="evaporation, %% volume per minute (bias example)")
    ap.add_argument("--drift-nm-min", type=float, default=0.0, help="extra linear gap drift (nm/min)")
    ap.add_argument("--sigma-R", type=float, default=1e-3, help="reflectance noise per frame")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--outdir", default=str(OUTPUT_DIR)); ap.add_argument("-datadir", default=str(DATA_DIR))
    a = ap.parse_args()
    for d in (a.outdir, a.datadir):
        Path(d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cav = build_cavity(a.gold_top, a.gold_bottom, (a.mc_lambda, a.mc_eps, a.fwhm))
    lam_exc = a.lam_exc or a.mc_lambda
    kbr, Leq, sd = load_equilibrium(a.law)
    L_res, _ = O.resonant_gap(cav, a.mc_lambda)
    kbr0 = float(np.interp(L_res, Leq[::-1], kbr[::-1]))

    print("=" * 78); print("Kinetics_CS5"); print("=" * 78)
    print(f"  cavity: L = {L_res:.1f} nm (resonant with MC at {a.mc_lambda:.0f} nm), set by {kbr0:.3f} mM KBr ({a.law})")
    Ac = absorbed_mc_cavity(cav, lam_exc, L_res, a.conc, 1.0)[0]
    Ao = absorbed_mc_open(cav, lam_exc, L_res, a.conc, 1.0)[0]
    print(f"  [1] light absorbed by MC at {lam_exc:.0f} nm, {1e3 * a.conc:g} mM: cavity {100 * Ac:.2f} %, open layer {100 * Ao:.3f} %"
          f"  -> enhancement eta = {Ac / Ao:.1f}")
    # Beer-Lambert check of the open-layer absorption (thin film, weak absorption)
    bl = a.mc_eps * a.conc * L_res * 1e-7                      # eps [M^-1 cm^-1] * c [M] * l [cm]
    print(f"  [2] open-layer check: absorbance eps*c*l = {bl:.4f}; 1-10^-A = {1 - 10 ** -bl:.4f}; TMM gives {Ao:.4f}"
          f" ({100 * (Ao / (1 - 10 ** -bl) - 1):+.1f} %, from interface reflections)")
    lam_s = np.arange(450.0, 750.0, 1.0)
    eta_s = absorbed_mc_cavity(cav, lam_s, L_res, a.conc, 1.0) / absorbed_mc_open(cav, lam_s, L_res, a.conc, 1.0)
    i = np.argmax(eta_s)
    print(f"      at this gap the largest enhancement is eta = {eta_s[i]:.2f} at {lam_s[i]:.0f} nm"
          " (gold interband absorption limits the cavity at the MC band; see figure 13)")
    F = photon_flux(a.irradiance, lam_exc)
    k0_cav = PHI_C * F * Ac / (a.conc * 1000 * N_A * L_res * 1e-9)
    k0_open = PHI_C * F * Ao / (a.conc * 1000 * N_A * L_res * 1e-9)
    print(f"  [3] initial photochemical ring-closing rate at {a.irradiance:g} mW/cm^2: cavity {k0_cav:.3e} s^-1, "
          f"open {k0_open:.3e} s^-1  (thermal: {K_C_TH:.1e} s^-1)")

    t_end = min(6.0 / max(k0_cav + K_C_TH + K_O_TH, 1e-6), 3 * 3600.0)
    no_drift = GapModel(kbr, Leq, sd, kbr0, 0.0, 0.0)
    t, x_cav = simulate(cav, no_drift, lam_exc, a.irradiance, a.conc, t_end, cavity=True)
    _, x_open = simulate(cav, no_drift, lam_exc, a.irradiance, a.conc, t_end, cavity=False)
    _, x_dark = simulate(cav, no_drift, lam_exc, 0.0, a.conc, t_end, cavity=True)
    k_cav, k_open = fit_exponential(t, x_cav), fit_exponential(t, x_open)
    print(f"  [4] fitted relaxation rate, no drift: cavity {k_cav:.3e} s^-1, open {k_open:.3e} s^-1 (ratio {k_cav / k_open:.1f});"
          f" MC fraction at end of run: cavity {x_cav[-1]:.3f}, open {x_open[-1]:.3f}")

    # sensitivity: what does 1 nm of gap change look like to a single-wavelength readout?
    lam1 = best_probe(cav, L_res, a.conc)
    dRdx = (cav.spectra(np.array([lam1]), L_res, a.conc, 1.0)["R"] - cav.spectra(np.array([lam1]), L_res, a.conc, 0.0)["R"])[0]
    dRdL = (cav.spectra(np.array([lam1]), L_res + 0.5, a.conc, 1.0)["R"] - cav.spectra(np.array([lam1]), L_res - 0.5, a.conc, 1.0)["R"])[0]
    print(f"  [5] best single probe wavelength {lam1:.0f} nm: dR/dx = {dRdx:.4f}, dR/dL = {dRdL:.4f} per nm"
          f"  -> 1 nm of gap change mimics a change of x by {abs(dRdL / dRdx):.2f}")

    # bias example
    lam_probe = np.linspace(450.0, 720.0, 12)
    frames = np.linspace(0.0, t_end, a.frames)
    def bias_run(evap, jitter=False):
        g = GapModel(kbr, Leq, sd, kbr0, evap, a.drift_nm_min)
        tt, xx = simulate(cav, g, lam_exc, a.irradiance, a.conc, t_end, cavity=True)
        xf = np.interp(frames, tt, xx)
        Rm, Lt = readout(cav, g, frames, xf, a.conc, np.concatenate([[lam1], lam_probe]), a.sigma_R, rng, jitter=jitter)
        x_app = single_wavelength_x(cav, Rm[:, 0], g.L(0.0), a.conc, lam1)
        x_rec, L_rec = gap_aware_x(cav, Rm[:, 1:], lam_probe, a.conc, g.L(0.0))
        kt = fit_exponential(frames, xf)
        try:
            ka = fit_exponential(frames, x_app)
        except RuntimeError:
            ka = np.nan
        kr = fit_exponential(frames, x_rec)
        return frames, xf, x_app, x_rec, Lt, L_rec, kt, ka, kr, g
    fr, xf, xa, xr, Lt, Lr, kt, ka, kr, g = bias_run(a.evap)
    print(f"  [6] evaporation {a.evap:g} %/min (no jitter): gap {g.L(0):.1f} -> {g.L(t_end):.1f} nm over {t_end / 60:.1f} min;"
          f" k_true = {kt:.3e}, single-wavelength k = {ka:.3e} ({ka / kt:.2f}x), gap-aware k = {kr:.3e} ({kr / kt:.2f}x)")
    print(f"      gap recovered by the multi-wavelength fit: rms error {np.sqrt(np.mean((Lr - Lt) ** 2)):.2f} nm")
    evs = np.array([0.0, 0.1, 0.25, 0.5, 1.0])
    scan = {"evap": evs, "app": [], "rec": []}
    for e in evs:
        out = bias_run(e)
        scan["app"].append(out[7] / out[6]); scan["rec"].append(out[8] / out[6])
    scan["app"], scan["rec"] = np.array(scan["app"]), np.array(scan["rec"])
    print("  [7] k_measured / k_true vs evaporation (%/min), no jitter:")
    for e, ra, rr in zip(evs, scan["app"], scan["rec"]):
        print(f"      {e:5.2f}   single wavelength {ra:6.2f}   gap-aware {rr:6.2f}")
    jr = bias_run(0.0, jitter=True)
    sx_app, sx_rec = np.nanstd(jr[2] - jr[1]), np.nanstd(jr[3] - jr[1])
    print(f"  [8] Brownian gap jitter (sigma_L = {g.sigma(0):.2f} nm), no drift: per-frame error in x:"
          f" single wavelength {sx_app:.3f}, gap-aware {sx_rec:.3f};")
    print(f"      k/k_true: single wavelength {jr[7] / jr[6]:.2f}, gap-aware {jr[8] / jr[6]:.2f}"
          f"  (gap tracked to {np.sqrt(np.mean((jr[5] - jr[4]) ** 2)):.2f} nm rms)")
    print("=" * 78)

    table = Path(a.datadir) / "kinetics_summary.csv"
    np.savetxt(table, np.column_stack([evs, scan["app"], scan["rec"]]), delimiter=",", comments="",
               header=f"evap_pct_per_min,k_single_over_true,k_gapaware_over_true  (L0={L_res:.1f} nm, c={a.conc} M, "
                      f"eta={Ac / Ao:.2f}, k_cav={k_cav:.3e}, k_open={k_open:.3e} s^-1)")
    runs = {"cavity, illuminated": (t, x_cav, "#B8860B", "-"), "open layer, illuminated": (t, x_open, "0.4", "--"),
            "dark (thermal only)": (t, x_dark, "0.7", ":")}
    made = [fig_enhancement(cav, L_res, a.conc, kbr, Leq, a.outdir), fig_kinetics(runs, a.outdir),
            fig_bias((fr, xf, xa, xr), jr[:4], a.evap, g.sigma(0), scan, a.outdir), table]
    print("Written:"); [print("  ", p) for p in made]

if __name__ == "__main__":
    main()

print("Done, dude")