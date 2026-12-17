"""
DoubleLayer_CS3.py  -  this code is all about the electrostatic double-layer repulsion, the Casimir trap and its equilibrium gap

It pulls the Casimir free energy from CS1 and CS2

MODEL (energies per unit area of the flake, L = gap)
    U(L) = F_C(L) + W_EDL(L) + p_g * L
  F_C   : Casimir-Lifshitz free energy from Lifshitz_CS2 (n >= 1 terms + ion-screened n = 0 term)
  W_EDL : double-layer repulsion between the two (equally) charged gold surfaces, 1:1 electrolyte,
          Debye length lambda_D, bulk ion density n0 = 1000 N_A I (per species, I in mM = mol/m^3):
     'lsa'       (default) nonlinear Poisson-Boltzmann, weak overlap (L >> lambda_D), any potential:
                 W = 64 n0 kT lambda_D gamma^2 exp(-L/lambda_D),   gamma = tanh(e psi0 / 4 kT)
     'cc_linear' linear PB, constant charge:     W = (sigma^2 lambda_D / eps eps0) [coth(L/2 lambda_D) - 1]
     'cp_linear' linear PB, constant potential:  W = (eps eps0 psi0^2 / lambda_D) [1 - tanh(L/2 lambda_D)]
     check: exact nonlinear PB at constant potential (midplane-potential integral), run_checks() [3]
  Surface potential - charge (Grahame):  sigma = sqrt(8 eps eps0 n0 kT) sinh(e psi0 / 2 kT)
  p_g   : buoyancy-corrected weight per area of the flake, (rho_Au - rho_w) g d_t  (pulls the flake down;
          gravity=-1 in solve_trap reverses it). It shifts L_eq by ~0.1 nm, kept for completeness.

  Surface-charge laws for the salt scan (KBr varied at fixed 0.05 mM CTAB, as in Hoskova et al., PNAS 2025):
     'const_sigma' : sigma fixed (default 1.38 mC/m^2, Hoskova's value at 0.3 mM KBr)
     'hoskova_fit' : sigma(I) = -0.44 + 4.6 * I^0.7  [mC/m^2, I = ionic strength in mM = KBr + CTAB], the power-law
                     fit to the measured surface charge in Hoskova et al. PNAS 2025, Fig. 4A (I definition: check
                     the paper's Methods; this script counts CTAB in I). psi0 then follows from Grahame.
     'zeta_log'    : psi0 = zeta_ref + slope * log10([KBr]/0.3 mM), zeta_ref = 33 mV, slope = +34 mV/decade
                     (Hoskova report a 34 +/- 2 mV/decade slope. The POSITIVE sign is inferred, not read: the
                      inverse problem below needs psi0 to rise by ~35 mV/decade to reproduce their gap range,
                      consistent with more CTA+ adsorbing as [Br-] rises. Check the sign in the paper.)

  Equilibrium: L_eq where dU/dL = 0 with U'' > 0 (the stable root at the larger gap), the smaller root L_b
  is the barrier against collapse into contact (aggregation). Thermal statistics of one flake of area A:
     P(L) ~ exp(-A [U(L) - U(L_eq)] / kT)  ->  mean gap, standard deviation sigma_L, stiffness k = A U''(L_eq)
  Inverse problem: the surface charge that puts the equilibrium at a measured gap,
     P_EDL(L_eq) = -P_C(L_eq) + p_g   (LSA solved in closed form for gamma, then psi0, then sigma).

That's all 
"""
# Libraries and important values here

import sys
import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import Electrostatics_CS1 as E        # step CS1: eps(i xi)
import Lifshitz_CS2 as Lf             # step CS2: Casimir free energy

OUTPUT_DIR, DATA_DIR = HERE / "Casimir Images", HERE / "Casimir Data"
E_CHARGE, EPS0, KB_J, N_A = Lf.E_CHARGE, Lf.EPS0, Lf.KB_J, Lf.N_A
RHO_AU, RHO_W, G = 19300.0, 997.0, 9.81
ZETA_REF_MV, ZETA_SLOPE_MV = 33.0, +34.0      # zeta_log law
HOSKOVA_FIT_A, HOSKOVA_FIT_B, HOSKOVA_FIT_P = -0.44, 4.6, 0.7   # Hoskova 2025 Fig. 4A: sigma = A + B I^P (mC/m^2, I in mM)

# Hoskova et al., PNAS 2025:

LAWS = ("const_sigma", "zeta_log", "hoskova_fit")
LAW_CODE = {"const_sigma": 0, "zeta_log": 1, "hoskova_fit": 2}
HOSKOVA = {"sigma_mC": 1.38, "zeta_mV": 33.0, "kbr_ref": 0.30, "slope_mV_dec": 34.0,
           "Leq_range_nm": (193.0, 93.0), "sd_range_nm": (5.0, 1.0), "stable_kbr": (0.155, 0.80),
           "aggregation_kbr": 1.2}

# Electrolyte and double layer

def eps_static():
    return float(E.eps_water_fiedler(0.0))

def n0_per_m3(I_mM):
    return I_mM * N_A                      # mM = mol/m^3, per ion species

def grahame_sigma(psi0_V, I_mM, T):
    kT = KB_J * T
    return np.sqrt(8 * eps_static() * EPS0 * n0_per_m3(I_mM) * kT) * np.sinh(E_CHARGE * psi0_V / (2 * kT))

def grahame_psi(sigma_Cm2, I_mM, T):
    kT = KB_J * T
    return 2 * kT / E_CHARGE * np.arcsinh(sigma_Cm2 / np.sqrt(8 * eps_static() * EPS0 * n0_per_m3(I_mM) * kT))

def edl(L_nm, psi0_V, I_mM, T, form="lsa"):
    """Double-layer energy W [J/m^2] and pressure P [Pa] (> 0 = repulsive) at gaps L_nm"""
    L = np.asarray(L_nm, float) * 1e-9
    lam = Lf.debye_length_nm(I_mM, T) * 1e-9
    kT, ee = KB_J * T, eps_static() * EPS0
    if form == "lsa":
        g = np.tanh(E_CHARGE * psi0_V / (4 * kT))
        P = 64 * n0_per_m3(I_mM) * kT * g**2 * np.exp(-L / lam)
        W = P * lam
    elif form == "cc_linear":
        s = grahame_sigma(psi0_V, I_mM, T)
        x = L / (2 * lam)
        W = s**2 * lam / ee * (1 / np.tanh(x) - 1)
        P = s**2 / (2 * ee) / np.sinh(x)**2
    elif form == "cp_linear":
        x = L / (2 * lam)
        W = ee * psi0_V**2 / lam * (1 - np.tanh(x))
        P = ee * psi0_V**2 / (2 * lam**2) / np.cosh(x)**2
    else:
        raise ValueError(form)
    return W, P

def pb_exact_cp_pressure(L_nm, psi0_V, I_mM, T):
    """Exact nonlinear PB disjoining pressure between two plates at constant potential psi0 
    kappa L/2 = int_{y_m}^{y0} dy / sqrt(2 (cosh y - cosh y_m)),  P = 2 n0 kT (cosh y_m - 1)"""
    
    kT = KB_J * T
    y0 = E_CHARGE * psi0_V / kT
    kap = 1.0 / Lf.debye_length_nm(I_mM, T)
    out = []
    for L in np.atleast_1d(L_nm):
        def half_width(ym):           # substitution y = ym + u^2 removes the endpoint singularity (a Claude fix)
            # cosh(ym+b) - cosh(ym) = 2 sinh(ym + b/2) sinh(b/2): no cancellation at small u
            def f(u):
                if u < 1e-7:
                    return 2.0 / np.sqrt(2.0 * np.sinh(ym))
                return 2.0 * u / np.sqrt(4.0 * np.sinh(ym + 0.5 * u * u) * np.sinh(0.5 * u * u))
            return quad(f, 0.0, np.sqrt(y0 - ym), limit=400)[0]
        ym = brentq(lambda ym: half_width(ym) - kap * L / 2, 1e-10, y0 * (1 - 1e-9))
        out.append(2 * n0_per_m3(I_mM) * kT * (np.cosh(ym) - 1))
    return np.array(out)

# Casimir part on a grid

class CasimirTable:
    """F_C and P_C on a 1 nm grid; n >= 1 computed once, the screened n = 0 term added per ionic strength"""
    def __init__(self, cavity, L_grid):
        from scipy.interpolate import CubicSpline
        self.CubicSpline = CubicSpline
        self.L = np.asarray(L_grid, float)
        self.base = replace(cavity, zero_freq="drop").prepare(self.L.min())
        F, P = np.empty_like(self.L), np.empty_like(self.L)
        for i in range(0, len(self.L), 40):               # chunks keep memory small on a laptop
            r = self.base.compute(self.L[i:i + 40])
            F[i:i + 40], P[i:i + 40] = r["F"], r["P"]
        self.F_n, self.P_n = F, P

    def at_salt(self, kbr_mM, ctab_mM, zero_freq="screened"):
        c = replace(self.base, kbr_mM=kbr_mM, ctab_mM=ctab_mM, zero_freq=zero_freq)
        c.kT, c.lambda_D = E.KB_EV * c.T, Lf.debye_length_nm(kbr_mM + ctab_mM, c.T)
        F0, P0 = c.zero_frequency(self.L)
        F = self.F_n + F0 * Lf.EV_NM2_TO_J_M2
        P = self.P_n + P0 * Lf.EV_NM3_TO_PA
        return self.CubicSpline(self.L, F), self.CubicSpline(self.L, P)

# Setting up the trap

def psi0_for(kbr_mM, ctab_mM, T, law, sigma_mC, zeta_ref_mV, slope_mV):
    I = kbr_mM + ctab_mM
    if law == "const_sigma":
        return grahame_psi(sigma_mC * 1e-3, I, T)
    if law == "hoskova_fit":
        sig = HOSKOVA_FIT_A + HOSKOVA_FIT_B * I ** HOSKOVA_FIT_P          # mC/m^2
        return grahame_psi(max(sig, 1e-6) * 1e-3, I, T)
    if law == "zeta_log":
        return 1e-3 * (zeta_ref_mV + slope_mV * np.log10(kbr_mM / HOSKOVA["kbr_ref"]))
    raise ValueError(law)

def solve_trap(cas, kbr_mM, ctab_mM, T, psi0_V, area_um2, d_top_nm, form="lsa", gravity=+1.0,
               zero_freq="screened"):
    """Equilibrium, barrier and thermal statistics for one salt condition."""
    from scipy.optimize import brentq
    Fs, Ps = cas.at_salt(kbr_mM, ctab_mM, zero_freq)
    I = kbr_mM + ctab_mM
    pg = gravity * (RHO_AU - RHO_W) * G * d_top_nm * 1e-9          # Pa
    Lf_ = np.arange(cas.L.min(), cas.L.max(), 0.01)
    Ptot = Ps(Lf_) + edl(Lf_, psi0_V, I, T, form)[1] - pg          # net pressure (> 0 pushes plates apart)
    s = np.sign(Ptot)
    idx = np.where(s[:-1] != s[1:])[0]
    f = lambda L: Ps(L) + edl(L, psi0_V, I, T, form)[1] - pg
    roots = [brentq(f, Lf_[i], Lf_[i + 1]) for i in idx]
    stable = [r for r, i in zip(roots, idx) if Ptot[i] > 0 > Ptot[i + 1]]     # repulsive - attractive
    barrier = [r for r, i in zip(roots, idx) if Ptot[i] < 0 < Ptot[i + 1]]
    out = {"kbr_mM": kbr_mM, "I_mM": I, "lambda_D_nm": Lf.debye_length_nm(I, T), "psi0_mV": 1e3 * psi0_V,
           "sigma_mC": 1e3 * grahame_sigma(psi0_V, I, T), "L_eq_nm": np.nan, "L_barrier_nm": np.nan,
           "mean_nm": np.nan, "sd_nm": np.nan, "k_N_per_m": np.nan, "barrier_kT": np.nan}
    if not stable:
        return out
    Leq = max(stable)
    U = lambda L: Fs(L) + edl(L, psi0_V, I, T, form)[0] + pg * L * 1e-9
    A, kT = area_um2 * 1e-12, KB_J * T
    Lb = max([b for b in barrier if b < Leq], default=np.nan)
    lo = Lb if np.isfinite(Lb) else cas.L.min()
    grid = np.arange(lo, min(cas.L.max(), Leq + 80.0), 0.01)
    w = np.exp(-A * (U(grid) - U(Leq)) / kT)
    w /= np.trapezoid(w, grid) if hasattr(np, "trapezoid") else np.trapz(w, grid)
    trap = getattr(np, "trapezoid", None) or np.trapz
    mean = trap(grid * w, grid); sd = np.sqrt(trap((grid - mean) ** 2 * w, grid))
    h = 0.05
    k = A * (U(Leq + h) - 2 * U(Leq) + U(Leq - h)) / (h * 1e-9) ** 2
    out.update(L_eq_nm=Leq, L_barrier_nm=Lb, mean_nm=mean, sd_nm=sd, k_N_per_m=k,
               barrier_kT=A * (U(Lb) - U(Leq)) / kT if np.isfinite(Lb) else np.nan)
    return out

def sigma_needed(cas, kbr_mM, ctab_mM, T, L_eq_nm, d_top_nm, gravity=+1.0):
    """Inverse problem (LSA): surface potential/charge that makes L_eq_nm the equilibrium."""
    _, Ps = cas.at_salt(kbr_mM, ctab_mM)
    I = kbr_mM + ctab_mM
    pg = gravity * (RHO_AU - RHO_W) * G * d_top_nm * 1e-9
    need = -Ps(L_eq_nm) + pg
    lam = Lf.debye_length_nm(I, T)
    g2 = need / (64 * n0_per_m3(I) * KB_J * T * np.exp(-L_eq_nm / lam))
    if not (0 < g2 < 1):
        return np.nan, np.nan
    psi = 4 * KB_J * T / E_CHARGE * np.arctanh(np.sqrt(g2))
    return 1e3 * psi, 1e3 * grahame_sigma(psi, I, T)

# Running the checks now

def run_checks(cas, cfg):
    T = cfg["T"]
    print("=" * 78); print("DoubleLayer_CS3 checks"); print("=" * 78)
    for kbr in (0.155, 0.30, 0.80):
        print(f"  [1] KBr {kbr:5.3f} mM + CTAB {cfg['ctab']} mM: lambda_D = {Lf.debye_length_nm(kbr + cfg['ctab'], T):5.2f} nm")
    for lab, I in (("KBr + CTAB", 0.30 + cfg["ctab"]), ("KBr only", 0.30)):
        print(f"  [2] Grahame, sigma = {HOSKOVA['sigma_mC']} mC/m^2 at 0.3 mM KBr, I = {lab}: psi0 = "
              f"{1e3 * grahame_psi(HOSKOVA['sigma_mC'] * 1e-3, I, T):.1f} mV  (Hoskova: {HOSKOVA['zeta_mV']:.0f} mV)")
    I = 0.30 + cfg["ctab"]; psi = 33e-3; lam = Lf.debye_length_nm(I, T)
    Ls = np.array([3, 5, 8, 12]) * lam
    try:
        pex = pb_exact_cp_pressure(Ls, psi, I, T)
        for form in ("lsa", "cc_linear", "cp_linear"):
            print(f"  [3] {form:9s} / exact nonlinear PB (const. potential) at L/lambda_D = 3,5,8,12:",
                  np.round(edl(Ls, psi, I, T, form)[1] / pex, 3))
    except ImportError:
        print("  [3] scipy missing: skipped exact PB check")
    r = solve_trap(cas, 0.30, cfg["ctab"], T, psi0_for(0.30, cfg["ctab"], T, "const_sigma", cfg["sigma"], ZETA_REF_MV, ZETA_SLOPE_MV),
                   cfg["area"], cfg["d_top"])
    for grav, lab in ((0.0, "no gravity"), (-1.0, "upside down")):
        r2 = solve_trap(cas, 0.30, cfg["ctab"], T, psi0_for(0.30, cfg["ctab"], T, "const_sigma", cfg["sigma"], ZETA_REF_MV, ZETA_SLOPE_MV),
                        cfg["area"], cfg["d_top"], gravity=grav)
        print(f"  [4] gravity: L_eq shift with '{lab}' = {r2['L_eq_nm'] - r['L_eq_nm']:+.3f} nm")
    print(f"  [5] 0.3 mM KBr, sigma = {cfg['sigma']} mC/m^2, A = {cfg['area']} um^2: L_eq = {r['L_eq_nm']:.1f} nm, "
          f"barrier at {r['L_barrier_nm']:.1f} nm ({r['barrier_kT']:.0f} kT), sd = {r['sd_nm']:.2f} nm, "
          f"k = {1e3 * r['k_N_per_m']:.2f} mN/m")
    rz = solve_trap(cas, 0.30, cfg["ctab"], T, psi, cfg["area"], cfg["d_top"], zero_freq="unscreened")
    rs = solve_trap(cas, 0.30, cfg["ctab"], T, psi, cfg["area"], cfg["d_top"])
    print(f"  [6] n=0 term: L_eq screened {rs['L_eq_nm']:.2f} nm vs unscreened {rz['L_eq_nm']:.2f} nm")
    for form in ("cc_linear", "cp_linear"):
        rf = solve_trap(cas, 0.30, cfg["ctab"], T, psi, cfg["area"], cfg["d_top"], form=form)
        print(f"  [7] EDL form '{form}': L_eq = {rf['L_eq_nm']:.2f} nm (lsa: {rs['L_eq_nm']:.2f} nm)")
    print("=" * 78)

# Generating the result images here 

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})
    return plt

SALT_COLORS = {0.155: "#9ecae1", 0.30: "#4292c6", 0.80: "#08519c"}

def fig_trap(cas, cfg, outdir, tag=""):
    plt = _style(); T = cfg["T"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    I = 0.30 + cfg["ctab"]; psi = psi0_for(0.30, cfg["ctab"], T, "const_sigma", cfg["sigma"], ZETA_REF_MV, ZETA_SLOPE_MV)
    L = np.linspace(cas.L.min(), 300, 600)
    _, Ps = cas.at_salt(0.30, cfg["ctab"])
    pg = (RHO_AU - RHO_W) * G * cfg["d_top"] * 1e-9
    a.semilogy(L, -Ps(L), color="#B8860B", lw=1.6, label="Casimir attraction |P$_C$|")
    a.semilogy(L, edl(L, psi, I, T)[1], color="#4292c6", lw=1.6, label="double-layer repulsion P$_{EDL}$")
    a.axhline(pg, color="0.5", ls=":", lw=1.0, label="flake weight (buoyant)")
    r = solve_trap(cas, 0.30, cfg["ctab"], T, psi, cfg["area"], cfg["d_top"])
    for x, lab in ((r["L_barrier_nm"], "barrier"), (r["L_eq_nm"], "L$_{eq}$")):
        a.axvline(x, color="0.75", lw=0.8); a.text(x + 3, 2e2, lab, fontsize=7, color="0.35")
    a.set_ylim(1e-3, 1e3); a.set_xlabel("gap L (nm)"); a.set_ylabel("pressure (Pa)")
    a.set_title("Forces at 0.3 mM KBr: two crossings"); a.legend(loc="lower left")
    A, kT = cfg["area"] * 1e-12, KB_J * T
    for kbr, col in SALT_COLORS.items():
        Ii = kbr + cfg["ctab"]; p = psi0_for(kbr, cfg["ctab"], T, cfg["law"], cfg["sigma"], ZETA_REF_MV, ZETA_SLOPE_MV)
        Fs, _ = cas.at_salt(kbr, cfg["ctab"])
        U = Fs(L) + edl(L, p, Ii, T)[0] + pg * L * 1e-9
        rr = solve_trap(cas, kbr, cfg["ctab"], T, p, cfg["area"], cfg["d_top"])
        Umin = Fs(rr["L_eq_nm"]) + edl(rr["L_eq_nm"], p, Ii, T)[0] + pg * rr["L_eq_nm"] * 1e-9
        b.plot(L, A * (U - Umin) / kT, color=col, lw=1.5, label=f"{kbr:g} mM KBr")
    b.set_xlim(20, 280); b.set_ylim(0, 40)
    b.set_xlabel("gap L (nm)"); b.set_ylabel(r"$A\,[U(L)-U(L_{eq})]$ / k$_B$T")
    b.set_title(f"Trap wells for a {cfg['area']:g} µm² flake"); b.legend(loc="upper right")
    for ax, l in ((a, "a"), (b, "b")):
        ax.text(-0.18, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.subplots_adjust(wspace=0.35)
    path = Path(outdir) / f"06_trap_potential{tag}.png"; fig.savefig(path); plt.close(fig); return path

def fig_equilibrium(scan, cfg, outdir, measured=None, tag=""):
    plt = _style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for law, (ls, lab) in {"const_sigma": ("-", f"constant σ = {cfg['sigma']} mC/m²"),
                           "zeta_log": ("--", "ζ = 33 mV + 34 mV/decade"),
                           "hoskova_fit": (":", "σ(I) from Hoskova Fig. 4A")}.items():
        d = scan[law]
        a.plot(d["kbr"], d["L_eq_nm"], ls=ls, color="#08519c", lw=1.5, label=lab)
        b.plot(d["kbr"], d["sd_nm"], ls=ls, color="#08519c", lw=1.5, label=lab)
    d = scan["const_sigma"]
    a.fill_between(d["kbr"], d["L_eq_nm"] - d["sd_nm"], d["L_eq_nm"] + d["sd_nm"], color="#9ecae1", alpha=0.5, lw=0)
    if measured is not None:
        a.plot(measured["kbr"], measured["Leq"], "o", color="#d95f02", ms=4, label=measured["label"])
        if measured.get("sd") is not None:
            b.plot(measured["kbr"], measured["sd"], "o", color="#d95f02", ms=4, label=measured["label"])
    for ax in (a, b):
        ax.set_xscale("log"); ax.set_xlabel("[KBr] (mM)  (+0.05 mM CTAB)")
        ax.axvspan(*HOSKOVA["stable_kbr"], color="0.93", zorder=0)
        ax.set_xticks([0.1, 0.2, 0.5, 1.0]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1"])
    a.set_ylabel("equilibrium gap L$_{eq}$ (nm)"); a.set_title("More salt, smaller gap"); a.legend(loc="lower left")
    b.set_ylabel("thermal spread σ$_L$ (nm)"); b.set_title(f"Gap fluctuations, A = {cfg['area']:g} µm²")
    b.legend(loc="upper right")
    for ax, l in ((a, "a"), (b, "b")):
        ax.text(-0.18, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.subplots_adjust(wspace=0.35)
    path = Path(outdir) / f"07_equilibrium_vs_salt{tag}.png"; fig.savefig(path); plt.close(fig); return path

def fig_charge(scan, inverse, cfg, outdir, tag=""):
    plt = _style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    d = scan["const_sigma"]
    a.plot(d["kbr"], d["psi0_mV"], color="#08519c", lw=1.5, label=f"constant σ = {cfg['sigma']} mC/m² (Grahame)")
    k = np.geomspace(0.1, 1.2, 50)
    a.plot(k, ZETA_REF_MV + ZETA_SLOPE_MV * np.log10(k / 0.3), color="#08519c", ls="--", lw=1.5,
           label="33 mV + 34 mV/decade (slope sign inferred)")
    a.plot(scan["hoskova_fit"]["kbr"], scan["hoskova_fit"]["psi0_mV"], color="#08519c", ls=":", lw=1.5,
           label="σ(I) from Hoskova Fig. 4A (Grahame)")
    if inverse:
        a.plot([x[0] for x in inverse], [x[1] for x in inverse], "o", color="#d95f02", ms=4,
               label="needed to match measured L$_{eq}$")
    a.set_xscale("log"); a.set_xlabel("[KBr] (mM)"); a.set_ylabel("surface potential ψ$_0$ (mV)")
    a.set_xticks([0.1, 0.2, 0.5, 1.0]); a.set_xticklabels(["0.1", "0.2", "0.5", "1"])
    a.set_title("Surface potential vs salt"); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))
    for law, ls in (("const_sigma", "-"), ("zeta_log", "--"), ("hoskova_fit", ":")):
        b.plot(scan[law]["kbr"], scan[law]["barrier_kT"], ls=ls, color="#7a4f00", lw=1.5, label=law.replace("_", " "))
    b.axvline(HOSKOVA["aggregation_kbr"], color="#d95f02", lw=0.8)
    b.text(HOSKOVA["aggregation_kbr"] * 0.97, 0.95, "aggregation\nobserved", ha="right", va="top", fontsize=7,
           color="#d95f02", transform=b.get_xaxis_transform())
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlabel("[KBr] (mM)")
    b.set_xticks([0.1, 0.2, 0.5, 1.0]); b.set_xticklabels(["0.1", "0.2", "0.5", "1"])
    b.set_ylabel("barrier against contact (k$_B$T)"); b.set_title("Barrier shrinks as salt rises")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))
    for ax, l in ((a, "a"), (b, "b")):
        ax.text(-0.18, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.subplots_adjust(wspace=0.35)
    path = Path(outdir) / f"08_surface_charge_barrier{tag}.png"; fig.savefig(path); plt.close(fig); return path

# Main

def load_measured(path):
    """Optional digitised data: kbr_mM, Leq_nm[, sd_nm]. Accepts comma- or semicolon-separated files
    (Excel in Portuguese/European locales saves with ';') and decimal commas (0,155)."""
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8-sig", errors="ignore").splitlines() if l.strip()]
    sep = ";" if lines[0].count(";") > lines[0].count(",") else ","
    header = [h.strip().lower() for h in lines[0].split(sep)]
    rows = []
    for l in lines[1:]:
        cells = [c.strip().replace(",", ".") if sep == ";" else c.strip() for c in l.split(sep)]
        try:
            rows.append([float(c) for c in cells])
        except ValueError:
            print(f"Note: skipped a row of {Path(path).name} that is not all numbers: {l}")
    data = np.array(rows)
    col = {name: i for i, name in enumerate(header)}
    sd = data[:, col["sd_nm"]] if "sd_nm" in col else None
    return {"kbr": data[:, col["kbr_mm"]], "Leq": data[:, col["leq_nm"]], "sd": sd,
            "label": "Hoskova 2025 (digitised)"}

def main():
    ap = argparse.ArgumentParser(description="Double-layer repulsion + Casimir trap: equilibrium gap vs salt")
    ap.add_argument("--sigma", type=float, default=HOSKOVA["sigma_mC"], help="surface charge, mC/m^2")
    ap.add_argument("--law", default="const_sigma", choices=list(LAWS), help="law used in figure 06b")
    ap.add_argument("--area", type=float, default=20.0, help="flake overlap area, um^2 (Hoskova: 6-42)")
    ap.add_argument("--ctab", type=float, default=0.05, help="CTAB, mM")
    ap.add_argument("--d-top", type=float, default=30.0); ap.add_argument("--d-bottom", type=float, default=20.0)
    ap.add_argument("--water", default="fiedler2020", choices=["fiedler2020", "parsegian2006"])
    ap.add_argument("--gold-top", default=None); ap.add_argument("--gold-bottom", default=None)
    ap.add_argument("--measured", default=None, help="CSV kbr_mM,Leq_nm[,sd_nm] digitised from Hoskova 2025")
    ap.add_argument("--outdir", default=str(OUTPUT_DIR)); ap.add_argument("--datadir", default=str(DATA_DIR))
    a = ap.parse_args()
    for d in (a.outdir, a.datadir):
        Path(d).mkdir(parents=True, exist_ok=True)
    top = a.gold_top or ("Olmon-sc.csv" if (HERE / "Olmon-sc.csv").exists() else "olmon_sc")
    bot = a.gold_bottom or ("Olmon-ev.csv" if (HERE / "Olmon-ev.csv").exists() else "olmon_ev")
    cav = Lf.Cavity(gold_top=top, gold_bottom=bot, water=a.water, d_top_nm=a.d_top, d_bottom_nm=a.d_bottom)
    cfg = {"T": cav.T, "sigma": a.sigma, "area": a.area, "ctab": a.ctab, "d_top": a.d_top, "law": a.law}
    default = (a.sigma == HOSKOVA["sigma_mC"] and a.area == 20.0 and a.ctab == 0.05 and a.d_top == 30.0
               and a.d_bottom == 20.0 and a.water == "fiedler2020" and a.gold_top is None and a.gold_bottom is None
               and a.law == "const_sigma")
    tag = "" if default else f"_sig{a.sigma:g}_A{a.area:g}_{a.law}_{a.water}"
    print(f"Gold: flake = {top}, film = {bot}; water = {a.water}. Computing the Casimir table (about a minute)...")
    cas = CasimirTable(cav, np.arange(10.0, 401.0, 1.0))
    run_checks(cas, cfg)

    kbrs = np.geomspace(0.10, 1.2, 25)
    scan = {}
    for law in LAWS:
        rows = [solve_trap(cas, k, a.ctab, cav.T, psi0_for(k, a.ctab, cav.T, law, a.sigma, ZETA_REF_MV, ZETA_SLOPE_MV),
                           a.area, a.d_top) for k in kbrs]
        scan[law] = {key: np.array([r[key] for r in rows]) for key in rows[0]}
        scan[law]["kbr"] = kbrs
    measured = load_measured(resolve_path(a.measured)) if a.measured else {
        "kbr": np.array(HOSKOVA["stable_kbr"]), "Leq": np.array(HOSKOVA["Leq_range_nm"]),
        "sd": np.array(HOSKOVA["sd_range_nm"]), "label": "Hoskova 2025, range ends (approx.)"}
    inverse = []
    for k, L in zip(measured["kbr"], measured["Leq"]):
        psi_mV, sig_mC = sigma_needed(cas, k, a.ctab, cav.T, L, a.d_top)
        inverse.append((k, psi_mV, sig_mC))
    print("(barrier 'nan' = the barrier lies below the 10 nm grid edge, where this model is not valid)")
    for law in LAWS:
        d = scan[law]
        print(f"Salt scan ({law}):")
        print("   KBr[mM]  lambda_D  psi0[mV]  L_eq[nm]  sd[nm]  barrier[kT]")
        for i in range(0, len(kbrs), 3):
            print(f"   {kbrs[i]:6.3f}   {d['lambda_D_nm'][i]:6.2f}   {d['psi0_mV'][i]:6.1f}   {d['L_eq_nm'][i]:7.1f}  "
                  f"{d['sd_nm'][i]:6.2f}   {d['barrier_kT'][i]:9.3g}")
    print("Model vs measured gap (nm) at the measured salt values:")
    print("   KBr[mM]  measured   " + "   ".join(f"{law:>11s}" for law in LAWS))
    for k, L in zip(measured["kbr"], measured["Leq"]):
        vals = [np.interp(np.log(k), np.log(kbrs), scan[law]["L_eq_nm"]) for law in LAWS]
        print(f"   {k:6.3f}   {L:7.1f}   " + "   ".join(f"{v:11.1f}" for v in vals))
    for law in LAWS:
        model = np.interp(np.log(measured["kbr"]), np.log(kbrs), scan[law]["L_eq_nm"])
        ok = np.isfinite(model)
        rms = np.sqrt(np.mean((model[ok] - measured["Leq"][ok]) ** 2))
        print(f"   rms deviation, {law:11s}: {rms:5.1f} nm  (paper's gap precision: +/- 4 nm)")
    print("Inverse problem (surface potential / charge needed for the measured gap):")
    for k, p, s in inverse:
        print(f"   KBr {k:5.3f} mM: psi0 = {p:5.1f} mV, sigma = {s:5.2f} mC/m^2")

    rows = []
    for law in scan:
        for i in range(len(kbrs)):
            rows.append([LAW_CODE[law]] + [scan[law][key][i] for key in
                        ("kbr", "I_mM", "lambda_D_nm", "psi0_mV", "sigma_mC", "L_eq_nm", "sd_nm",
                         "k_N_per_m", "L_barrier_nm", "barrier_kT")])
    table = Path(a.datadir) / f"equilibrium_vs_salt{tag}.csv"
    np.savetxt(table, np.array(rows), delimiter=",", comments="",
               header="law(0=const_sigma;1=zeta_log;2=hoskova_fit),kbr_mM,I_mM,lambda_D_nm,psi0_mV,sigma_mC_m2,L_eq_nm,sd_nm,"
                      "k_N_per_m,L_barrier_nm,barrier_kT")
    made = [fig_trap(cas, cfg, a.outdir, tag), fig_equilibrium(scan, cfg, a.outdir, measured, tag),
            fig_charge(scan, inverse, cfg, a.outdir, tag), table]
    print("Written:"); [print("  ", p) for p in made]

def resolve_path(p):
    p = Path(p)
    return p if p.is_absolute() else (HERE / p).resolve()

if __name__ == "__main__":
    main()

print("Done, dude")