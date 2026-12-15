# Photoswitch Casimir Cavity Mini project
"""
This is the step 1 of the "digitl twin" project that holds the epsilon(i xi) module for the Casimir-cavity system.

A few things worth mentioning: 

- UNITS: every frequency is a photon energy in eV: "xi" = hbar*xi, "w" = hbar*omega.
- Matsubara frequencies: hbar*xi_n = 2*pi*n*k_B*T.

- IMPORTANT: the oscillator models here are fits made for the imaginary axis (van der Waals/Casimir).
On the real axis they are not accurate: as in the reference used -Fiedler's water gives n = 1.37 and k ~ 1e-2 at 589 nm


- Also very important ... SOURCES!
   Water, main : Fiedler et al., J. Phys. Chem. B 124, 3103 (2020), doi:10.1021/acs.jpcb.0c00410, Table 2 (298.15 K)
   Water, alt. : Parsegian, Van der Waals Forces (Cambridge Univ. Press, 2006), parameters AS REPRODUCED in
                 arXiv:2010.03436, Table 4 (secondary source; handbook not seen first-hand)
   Gold, interband oscillators + Drude (9 eV, 0.035 eV): Decca et al., Eur. Phys. J. C 51, 963 (2007),
                 doi:10.1140/epjc/s10052-007-0346-z, values as reproduced in arXiv:2506.20327 (SI Table I)
   Gold, Drude per sample + v_F: Olmon et al., Phys. Rev. B 86, 235147 (2012), doi:10.1103/PhysRevB.86.235147
                 EV evaporated 8.5 eV/14 fs, TS template-stripped 8.80 eV/13 fs, SC single crystal 8.1 eV/14 fs,
                 mean 8.45 eV/14 fs, Fermi velocity 1.40e8 cm/s, electron mean free path at ~20 nm
                 
    Gold, tabulated data (there is a .CSV file for this I'll put on Github): Olmon 2012 n,k (0.300-24.93 um) from refractiveindex.info
    Silica: I used a placeholder value, (one UV oscillator, n_D = 1.458), so there is no bibliographical reference for this yet.

"""
from pathlib import Path
import argparse
import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz

# ------------------------------------------------------------------ paths and constants
HERE = Path(__file__).resolve().parent            # expected: .../Space_Enviroment
OUTPUT_DIR = HERE / "Casimir Images"
KB_EV = 8.617333262e-5          # eV/K
HBAR_EVS = 6.582119569e-16      # eV s
HC_EV_NM = 197.3269804          # hbar*c, eV nm  (kappa [1/nm] = xi[eV] / HC_EV_NM)
EV_UM = 1.2398419843320026      # photon energy [eV] = EV_UM / wavelength [um]
T_DEFAULT = 298.15              # K, the temperature Fiedler's water model was fitted at
V_FERMI_AU = 1.40e6             # m/s, Olmon 2012

# ------------------------------------------------------------------ water
# Fiedler 2020, Table 2:  eps(i xi) = 1 + sum_i c_i/(1 + xi*tau_i) + sum_j c_j w_j^2 / (w_j^2 + g_j xi + xi^2)
FIEDLER_DEBYE = np.array([      # c_i, 1/tau_i [eV]
    [0.47,  6.84e-6],
    [72.62, 7.98e-5],
])
FIEDLER_OSC = np.array([        # w_j [eV], c_j, g_j [eV]
    [8.46e-4, 2.59e-1, 3.92e-4],   # infrared (7)
    [4.19e-3, 1.04,    7.43e-3],
    [2.12e-2, 1.62,    2.60e-2],
    [6.25e-2, 5.55e-1, 3.98e-2],
    [8.49e-2, 2.38e-1, 2.99e-2],
    [2.04e-1, 1.34e-2, 8.43e-3],
    [4.18e-1, 7.17e-2, 3.41e-2],
    [8.34,  4.47e-2, 0.75],        # ultraviolet / soft x-ray (12)
    [9.50,  3.27e-2, 1.12],
    [10.41, 4.66e-2, 1.26],
    [11.67, 6.67e-2, 1.58],
    [12.95, 7.42e-2, 1.65],
    [14.13, 9.30e-2, 1.86],
    [15.50, 7.79e-2, 2.22],
    [17.17, 7.9e-2,  2.7],
    [18.89, 4.18e-2, 2.82],
    [21.45, 1.07e-1, 6.87],
    [30.06, 1.33e-1, 18.28],
    [49.45, 5.66e-2, 36.28],
])
# Parsegian 2006 (via arXiv:2010.03436 Table 4): eps(i xi) = 1 + d/(1 + tau xi) + sum wp^2/(wt^2 + xi^2 + g xi)
PARSEGIAN_DEBYE = (74.8, 1.5267e4)   # d, tau [1/eV]
PARSEGIAN_OSC = np.array([           # wp [eV], wt [eV], g [eV]
    [2.5000e-2, 2.07e-2, 1.5e-2],
    [5.9161e-2, 6.9e-2,  3.8e-2],
    [3.5777e-2, 9.2e-2,  2.8e-2],
    [2.3324e-2, 2.0e-1,  2.5e-2],
    [1.1619e-1, 4.2e-1,  5.6e-2],
    [1.6371,    8.25,    5.1e-1],
    [2.3812,    10.0,    8.8e-1],
    [3.4641,    11.4,    1.54],
    [5.1284,    13.0,    2.05],
    [5.8138,    14.9,    2.96],
    [9.6333,    18.5,    6.26],
])

def eps_water_fiedler(xi):
    xi = np.asarray(xi, float)[..., None]
    c, inv_tau = FIEDLER_DEBYE.T
    w, cj, g = FIEDLER_OSC.T
    return 1.0 + (c / (1.0 + xi / inv_tau)).sum(-1) + (cj * w**2 / (w**2 + g * xi + xi**2)).sum(-1)

def eps_water_parsegian2006(xi):
    xi = np.asarray(xi, float)[..., None]
    d, tau = PARSEGIAN_DEBYE
    wp, wt, g = PARSEGIAN_OSC.T
    return 1.0 + d / (1.0 + tau * xi[..., 0]) + (wp**2 / (wt**2 + xi**2 + g * xi)).sum(-1)

WATER_MODELS = {"fiedler2020": eps_water_fiedler, "parsegian2006": eps_water_parsegian2006}

def eps_water(xi, model="fiedler2020"):
    """eps(i xi) of water. model: 'fiedler2020' (default) or 'parsegian2006' (bracket)."""
    return WATER_MODELS[model](xi)

def eps_water_fiedler_realaxis(w):
    """Complex eps(omega) of the Fiedler fit. CHECKS ONLY -- not valid for visible optics (see header)."""
    w = np.asarray(w, float)[..., None]
    c, inv_tau = FIEDLER_DEBYE.T
    wj, cj, g = FIEDLER_OSC.T
    return 1.0 + (c / (1.0 - 1j * w / inv_tau)).sum(-1) + (cj * wj**2 / (wj**2 - 1j * w * g - w**2)).sum(-1)

# ------------------------------------------------------------------ gold
GOLD_INTERBAND = np.array([     # w_j [eV], f_j [eV^2], g_j [eV]   (Decca et al. 2007)
    [3.05,  7.091, 0.75],
    [4.15,  41.46, 1.85],
    [5.4,   2.7,   1.0],
    [8.5,   154.7, 7.0],
    [13.5,  44.55, 6.0],
    [21.5,  309.6, 9.0],
])
GOLD_DRUDE = {                   # preset: (hbar*omega_p [eV], hbar*gamma [eV])
    "decca2007":  (9.0,  0.035),
    "olmon_ev":   (8.5,  HBAR_EVS / 14e-15),   # evaporated film      -> bottom mirror
    "olmon_sc":   (8.1,  HBAR_EVS / 14e-15),   # single crystal       -> floating flake
    "olmon_ts":   (8.80, HBAR_EVS / 13e-15),   # template-stripped
    "olmon_mean": (8.45, HBAR_EVS / 14e-15),   # mean of the three samples
}

def gold_drude(preset="decca2007", thickness_nm=None, A=1.0):
    """(omega_p, gamma) in eV. With thickness_nm, adds the classical size effect
    gamma_eff = gamma_bulk + A * hbar * v_F / d  (A ~ 1; matters when d ~ the ~20 nm mean free path)."""
    Wp, gam = GOLD_DRUDE[preset]
    if thickness_nm is not None:
        gam = gam + A * HBAR_EVS * V_FERMI_AU / (thickness_nm * 1e-9)
    return Wp, gam

def eps_gold(xi, preset="decca2007", thickness_nm=None, A=1.0):
    """eps(i xi) of gold: 1 + Wp^2/(xi (xi+gamma)) + sum_j f_j/(w_j^2 + g_j xi + xi^2). xi > 0 (diverges at 0)."""
    Wp, gam = gold_drude(preset, thickness_nm, A)
    xi = np.asarray(xi, float)
    w, f, g = GOLD_INTERBAND.T
    inter = (f / (w**2 + g * xi[..., None] + xi[..., None]**2)).sum(-1)
    with np.errstate(divide="ignore"):
        return 1.0 + Wp**2 / (xi * (xi + gam)) + inter

def eps_gold_osc_realaxis(w, preset="decca2007"):
    """Complex eps(omega) of the oscillator model. Used ONLY as the >4.14 eV tail of the KK route.
    Not valid for visible optics (gives ~ -10.5+2.1i at 600 nm)."""
    Wp, gam = GOLD_DRUDE[preset]
    w = np.asarray(w, float)
    wj, f, g = GOLD_INTERBAND.T
    inter = (f / (wj**2 - 1j * w[..., None] * g - w[..., None]**2)).sum(-1)
    return 1.0 - Wp**2 / (w * (w + 1j * gam)) + inter

# ------------------------------------------------------------------ silica (PLACEHOLDER)
def eps_silica_placeholder(xi, n_D=1.458, w_uv=10.0):
    """PLACEHOLDER: one UV oscillator with eps(0) = n_D^2, no IR term. Replace before quoting substrate effects."""
    xi = np.asarray(xi, float)
    return 1.0 + (n_D**2 - 1.0) / (1.0 + (xi / w_uv)**2)

# ------------------------------------------------------------------ Kramers-Kronig engine (a quadrature grid, no FFT)
def kk_grid(wmin=1e-9, wmax=1e4, n=5000):
    """Log-spaced real-frequency grid in eV. 5000 points already give <4e-7 error; the grid ENDS set the error."""
    return np.logspace(np.log10(wmin), np.log10(wmax), n)

def kk_imag_axis(w, eps2, xi):
    """eps(i xi) = 1 + (2/pi) int_0^inf w eps2(w)/(w^2+xi^2) dw, trapezoid in u = ln w."""
    w = np.asarray(w, float); eps2 = np.asarray(eps2, float)
    xi = np.atleast_1d(np.asarray(xi, float))
    integrand = (w**2 * eps2)[None, :] / (w[None, :]**2 + xi[:, None]**2)
    return 1.0 + (2.0 / np.pi) * _trapz(integrand, np.log(w), axis=1)

# ------------------------------------------------------------------ tabulated gold (refractiveindex.info files)
def load_nk_file(path):
    """Read Olmon n,k from refractiveindex.info: CSV (two blocks 'wl,n' and 'wl,k'), TXT (wl n k) or YAML.
    Wavelengths in um. Returns (w [eV] ascending, n, k)."""
    three, blocks, mode = [], {"n": {}, "k": {}}, "nk"
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.replace(",", " ").replace("\t", " ").strip()
        if not s:
            continue
        toks = s.split()
        try:
            nums = [float(t) for t in toks]
        except ValueError:
            low = [t.lower() for t in toks]
            if "k" in low and "n" not in low:
                mode = "k"
            elif "n" in low and "k" not in low:
                mode = "n"
            else:
                mode = "nk"
            continue
        if len(nums) >= 3:
            three.append(nums[:3])
        elif len(nums) == 2 and mode in ("n", "k"):
            blocks[mode][nums[0]] = nums[1]
    if three:
        lam, n, k = np.array(three).T
    else:
        common = sorted(set(blocks["n"]) & set(blocks["k"]))
        if not common:
            raise ValueError(f"no n,k data recognised in {path}")
        lam = np.array(common)
        n = np.array([blocks["n"][x] for x in common]); k = np.array([blocks["k"][x] for x in common])
    w = EV_UM / lam
    o = np.argsort(w)
    return w[o], n[o], k[o]

def eps_gold_tabulated_kk(xi, table, below_preset="olmon_sc", grid=None):
    """eps(i xi) by KK from tabulated eps2 = 2nk. Below the table: Olmon Drude of the same sample
    (below_preset); above the table: the Decca oscillator model's eps2. table = load_nk_file(path)."""
    w_tab, n_tab, k_tab = table
    e2_tab = 2.0 * n_tab * k_tab
    w = kk_grid() if grid is None else grid
    Wp, gam = GOLD_DRUDE[below_preset]
    e2 = np.imag(eps_gold_osc_realaxis(w, "decca2007"))
    low = w < w_tab[0]
    e2[low] = Wp**2 * gam / (w[low] * (w[low]**2 + gam**2))
    mid = (w >= w_tab[0]) & (w <= w_tab[-1])
    e2[mid] = np.interp(w[mid], w_tab, e2_tab)
    return kk_imag_axis(w, e2, xi)

# ------------------------------------------------------------------ Matsubara bookkeeping
def matsubara(n, T=T_DEFAULT):
    return 2.0 * np.pi * KB_EV * T * np.asarray(n)

def n_matsubara_needed(L_min_nm, T=T_DEFAULT, tol=1e-8, eps_m=1.75):
    xi_max = np.log(1.0 / tol) * HC_EV_NM / (2.0 * np.sqrt(eps_m) * L_min_nm)
    return int(np.ceil(xi_max / matsubara(1, T))), xi_max

# ------------------------------------------------------------------ checks
def run_checks(T=T_DEFAULT, table=None, table_preset="olmon_sc"):
    print("=" * 72)
    print(f"dielectrics_CS1 checks   (T = {T} K, hbar*xi_1 = {float(matsubara(1, T)):.4f} eV)")
    print("=" * 72)
    xs = np.logspace(-4, 3, 3000)
    models = {"water fiedler2020": eps_water_fiedler, "water parsegian2006": eps_water_parsegian2006,
              "silica placeholder": eps_silica_placeholder}
    models.update({f"gold {p}": (lambda x, p=p: eps_gold(x, p)) for p in GOLD_DRUDE})
    for name, f in models.items():
        v = f(xs)
        ok = bool(np.all(np.diff(v) <= 0) and np.all(v > 1))
        print(f"  {name:22s} real, >1, decreasing: {'PASS' if ok else 'FAIL'}")
    print(f"  water static eps(0): fiedler {float(eps_water_fiedler(0.0)):.2f}, parsegian {float(eps_water_parsegian2006(0.0)):.2f}")
    n = np.arange(1, 301); xin = matsubara(n, T)
    w = kk_grid()
    e_w = np.max(np.abs(kk_imag_axis(w, np.imag(eps_water_fiedler_realaxis(w)), xin) / eps_water_fiedler(xin) - 1))
    e_g = np.max(np.abs(kk_imag_axis(w, np.imag(eps_gold_osc_realaxis(w)), xin) / eps_gold(xin) - 1))
    print(f"  KK self-consistency (n=1..300): water {e_w:.1e}, gold {e_g:.1e}   (target < 1e-5)")
    for L in (50, 100, 200):
        print(f"  Matsubara terms for L_min = {L:3d} nm: {n_matsubara_needed(L, T)[0]}")
    idx = np.array([1, 3, 10, 100]); xi = matsubara(idx, T)
    print("  eps_gold(preset)/eps_gold(decca2007) - 1 at n = 1, 3, 10, 100:")
    for p in GOLD_DRUDE:
        print(f"     {p:11s}", np.round(eps_gold(xi, p) / eps_gold(xi) - 1, 3))
    for d in (20, 30):
        print(f"     olmon_ev, d={d} nm size effect", np.round(eps_gold(xi, "olmon_ev", d) / eps_gold(xi) - 1, 3))
    print("  water fiedler/parsegian - 1 at n = 1, 3, 10, 100:",
          np.round(eps_water_fiedler(xi) / eps_water_parsegian2006(xi) - 1, 3))
    if table is not None:
        w_tab, n_tab, k_tab = table
        e2_end = 2 * n_tab[-1] * k_tab[-1]
        e2_mod = float(np.imag(eps_gold_osc_realaxis(np.array([w_tab[-1]])))[0])
        print(f"  tabulated gold: {len(w_tab)} points, {w_tab[0]:.3f}-{w_tab[-1]:.3f} eV")
        print(f"     junction at {w_tab[-1]:.2f} eV: eps2 table {e2_end:.3f} vs Decca model {e2_mod:.3f} "
              f"(ratio {e2_end / e2_mod:.2f}; a large jump would bias the KK result)")
        ekk = eps_gold_tabulated_kk(xi, table, table_preset)
        print("     KK(table)/decca2007 - 1 at n = 1, 3, 10, 100:", np.round(ekk / eps_gold(xi) - 1, 3))
    print("=" * 72)

# ------------------------------------------------------------------ figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
                         "ytick.direction": "out", "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    return plt

GOLD_C, WATER_C, GREY = "#B8860B", "#1f6fb4", "#7f7f7f"

def fig_eps_imag_axis(T=T_DEFAULT, outdir=OUTPUT_DIR):
    """eps(i xi) of gold, water and substrate with the Matsubara frequencies."""
    plt = _style()
    xi = np.logspace(np.log10(0.05), 2, 600)
    xin = matsubara(np.arange(1, 200), T)
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.loglog(xi, eps_gold(xi), color=GOLD_C, lw=1.6)
    ax.loglog(xi, eps_gold(xi, "olmon_sc"), color=GOLD_C, lw=1.0, ls="--")
    ax.loglog(xi, eps_water_fiedler(xi), color=WATER_C, lw=1.6)
    ax.loglog(xi, eps_water_parsegian2006(xi), color=WATER_C, lw=1.0, ls="--")
    ax.loglog(xi, eps_silica_placeholder(xi), color=GREY, lw=1.0, ls=":")
    ax.plot(xin[::4], eps_gold(xin[::4]), "o", ms=2.2, color=GOLD_C)
    ax.plot(xin[::4], eps_water_fiedler(xin[::4]), "o", ms=2.2, color=WATER_C)
    band = [HC_EV_NM / (2 * np.sqrt(1.8) * 200), HC_EV_NM / (2 * np.sqrt(1.8) * 100)]
    ax.axvspan(*band, color="0.9", zorder=0)
    ax.text(np.sqrt(band[0] * band[1]), 1.2e4, "dominant\nrange", ha="center", va="center", fontsize=7, color="0.35")
    ax.text(3, 1.5e3, "Au, Decca 2007 (solid)\nAu, Olmon SC Drude (dashed)", color=GOLD_C, fontsize=7, va="center")
    ax.text(0.06, 6.0, "water: Fiedler 2020 (solid),\nParsegian 2006 (dashed)", color=WATER_C, fontsize=7, va="bottom")
    ax.text(0.06, 3.2, "silica placeholder (dotted)", color=GREY, fontsize=7, va="bottom")
    ax.set_xlabel(r"imaginary frequency $\hbar\xi$ (eV)")
    ax.set_ylabel(r"$\varepsilon(i\xi)$")
    ax.set_title("Gold–water contrast at Matsubara frequencies")
    ax.set_xlim(0.05, 100); ax.set_ylim(1, 3e4)
    path = Path(outdir) / "01_eps_imag_axis.png"
    fig.savefig(path); plt.close(fig)
    return path

def fig_model_sensitivity(T=T_DEFAULT, outdir=OUTPUT_DIR):
    """(a) gold Drude presets and size effect vs Decca; (b) water Fiedler vs Parsegian, per Matsubara index."""
    plt = _style()
    n = np.arange(1, 151); xi = matsubara(n, T)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True)
    ref = eps_gold(xi)
    styles = {"olmon_ev": ("-", "evaporated (EV)"), "olmon_sc": ("--", "single crystal (SC)"),
              "olmon_ts": (":", "template-stripped (TS)")}
    for p, (ls, lab) in styles.items():
        a.plot(n, 100 * (eps_gold(xi, p) / ref - 1), ls=ls, color=GOLD_C, lw=1.3, label=lab)
    a.plot(n, 100 * (eps_gold(xi, "olmon_sc", thickness_nm=30) / ref - 1), color="#7a4f00", lw=1.3,
           label="SC + 30 nm size effect")
    a.legend(loc="lower right")
    a.axhline(0, color=GREY, lw=0.6)
    a.set_xscale("log"); a.set_xlim(1, 150)
    a.set_xlabel("Matsubara index n"); a.set_ylabel(r"$\Delta\varepsilon_{Au}(i\xi_n)$ vs Decca 2007 (%)")
    a.set_title("Gold: Drude choice matters most at low n")
    rw = 100 * (eps_water_fiedler(xi) / eps_water_parsegian2006(xi) - 1)
    b.plot(n, rw, color=WATER_C, lw=1.3)
    b.axhline(0, color=GREY, lw=0.6)
    b.set_xlabel("Matsubara index n"); b.set_ylabel(r"Fiedler / Parsegian $-$ 1 (%)")
    b.set_title("Water: the two models differ by ~5%")
    for ax, l in ((a, "a"), (b, "b")):
        ax.text(-0.2, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.subplots_adjust(wspace=0.45)
    path = Path(outdir) / "02_model_sensitivity.png"
    fig.savefig(path); plt.close(fig)
    return path

def fig_tabulated_gold(table, label, preset, T=T_DEFAULT, outdir=OUTPUT_DIR):
    """(a) eps2 on the real axis: Olmon table vs Decca model (junction at the table end);
       (b) eps(i xi_n) from KK of the table vs the oscillator model."""
    plt = _style()
    w_tab, n_tab, k_tab = table
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    wr = np.logspace(np.log10(0.04), np.log10(30), 600)
    a.loglog(w_tab, 2 * n_tab * k_tab, color=GOLD_C, lw=1.6, label=f"Olmon {label} (table)")
    a.loglog(wr, np.imag(eps_gold_osc_realaxis(wr)), color=GREY, lw=1.0, ls="--", label="Decca model")
    a.axvline(w_tab[-1], color="0.8", lw=0.8)
    a.set_xlabel(r"photon energy $\hbar\omega$ (eV)"); a.set_ylabel(r"$\varepsilon_2(\omega)$")
    a.set_title("Real-axis loss: table and model tail"); a.legend(loc="upper right")
    n = np.arange(1, 151); xi = matsubara(n, T)
    ekk = eps_gold_tabulated_kk(xi, table, preset)
    b.plot(n, 100 * (ekk / eps_gold(xi) - 1), color=GOLD_C, lw=1.3, label="KK of table")
    b.plot(n, 100 * (eps_gold(xi, preset) / eps_gold(xi) - 1), color=GOLD_C, lw=1.0, ls="--",
           label=f"{preset} Drude + Decca")
    b.axhline(0, color=GREY, lw=0.6)
    b.set_xscale("log"); b.set_xlabel("Matsubara index n")
    b.set_ylabel(r"$\Delta\varepsilon_{Au}(i\xi_n)$ vs Decca 2007 (%)")
    b.set_title("Tabulated route vs oscillator model"); b.legend(loc="lower right")
    for ax, l in ((a, "a"), (b, "b")):
        ax.text(-0.2, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.subplots_adjust(wspace=0.45)
    path = Path(outdir) / f"03_gold_tabulated_{label}.png"
    fig.savefig(path); plt.close(fig)
    return path

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="eps(i xi) module: checks and figures")
    ap.add_argument("--T", type=float, default=T_DEFAULT, help="temperature in K")
    ap.add_argument("--gold-table", type=str, default=None,
                    help="refractiveindex.info Olmon file (CSV/TXT/YAML), e.g. data/Olmon-sc.csv")
    ap.add_argument("--outdir", type=str, default=str(OUTPUT_DIR))
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    table, label, preset = None, None, "olmon_sc"
    if args.gold_table:
        table = load_nk_file(args.gold_table)
        stem = Path(args.gold_table).stem.lower()
        label = "ev" if "ev" in stem else "ts" if "ts" in stem else "sc"
        preset = {"ev": "olmon_ev", "ts": "olmon_ts", "sc": "olmon_sc"}[label]

    run_checks(args.T, table, preset)
    made = [fig_eps_imag_axis(args.T, outdir), fig_model_sensitivity(args.T, outdir)]
    if table is not None:
        made.append(fig_tabulated_gold(table, label, preset, args.T, outdir))
    else:
        print("No --gold-table given: skipped figure 03 (tabulated Olmon gold).")
    print("Figures written:")
    for p in made:
        print("  ", p)

if __name__ == "__main__":
    main()