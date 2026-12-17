
"""
Optics_CS4.py  -  now its time for the optics of the photoswitch-loaded Casimir cavity 

WHAT IS BEING MODELLED HERE: normal incidence, light arriving from the glass side, as through an inverted microscope
    glass | Au film (evaporated, 20 nm) | gap L: water + photoswitch | Au flake (single crystal, 30 nm) | water
  * Real-axis optical constants are MEASURED data only (module 1 showed the oscillator fits fail on the real axis):
      gold   : Olmon et al., PRB 86, 235147 (2012), refractiveindex.info tables (Olmon-sc / Olmon-ev)
      water  : IAPWS 1997 formulation, Harvey, Gallagher & Levelt Sengers, J. Phys. Chem. Ref. Data 27, 761 (1998),
               doi:10.1063/1.556029 (k = 0 in the visible)
      glass  : fused silica, Malitson, JOSA 55, 1205 (1965), doi:10.1364/JOSA.55.001205
  * Photoswitch in the gap, spiropyran (SP, closed, UV-absorbing) <-> merocyanine (MC, open, visible-absorbing):
      eps_gap(w) = n_water^2 + x c * Lorentz_MC(w) + (1 - x) c * Lorentz_SP(w)
    each Lorentz band built from (peak wavelength, peak molar absorption coefficient eps_max, FWHM):
      alpha_max = ln(10) eps_max c ;  k_max = alpha_max lambda0 / 4 pi ;  eps2_max = 2 n_water k_max ;
      Lorentz:  eps(w) = f w0^2 / (w0^2 - w^2 - i gamma w),  gamma = FWHM,  f = eps2_max gamma / w0
    Defaults (CHECK / REPLACE with your chosen derivative):
      MC: lambda0 = 512 nm  (MC monitoring wavelength in water, Hammarson et al., J. Phys. Chem. B 117, 13561 (2013),
                             doi:10.1021/jp408781p -- taken as the band maximum),
          eps_max = 4.5e4 M^-1 cm^-1 (value quoted for merocyanines "ca. 45,000 at 550 nm" in the spiropyran
                             literature, solvent not stated), FWHM = 0.35 eV (ASSUMPTION; MC bands are broad).
      SP: lambda0 = 330 nm, eps_max = 1.0e4, FWHM = 0.5 eV (ILLUSTRATIVE; SP absorbs only in the UV).
    Real MC bands are asymmetric (vibronic shoulder); a single Lorentzian is the standard first model.
  * Transfer matrix (2x2, characteristic amplitudes per layer), giving r, t, R, T and the absorbed fraction in
    EVERY layer from the local field:  A_j = (k0 / n_0) int Im(eps_j) |E(z)|^2 dz   ->  check R + T + sum A_j = 1.
  * Strong coupling: reflectance maps vs gap; Rabi splitting = minimum dip separation across the anticrossing;
    strong coupling when Omega > (gamma_cav + gamma_MC) / 2 (gamma_cav from the empty-cavity dip width).
  * Mechanics link: L_eq(KBr) and sigma_L(KBr) from module 3 -> the salt that tunes the cavity onto MC, and
    spectra averaged over the Gaussian (harmonic) gap distribution.
"""
import sys
import argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import Electrostatics_CS1 as E          

OUTPUT_DIR, DATA_DIR = HERE / "Casimir Images", HERE / "Casimir Data"
HC_EV_NM = 1239.84198
T_K = 298.15

# measured optical constants
def n_water(lam_nm, T=T_K, rho=997.05):
    """IAPWS 1997 refractive index of water (Harvey et al. 1998)."""
    a = [0.244257733, 9.74634476e-3, -3.73234996e-3, 2.68678472e-4, 1.58920570e-3,
         2.45934259e-3, 0.900704920, -1.66626219e-2]
    luv, lir = 0.2292020, 5.432937
    Tb, rb, lb = T / 273.15, rho / 1000.0, np.asarray(lam_nm, float) / 589.0
    rhs = rb * (a[0] + a[1] * rb + a[2] * Tb + a[3] * lb**2 * Tb + a[4] / lb**2
                + a[5] / (lb**2 - luv**2) + a[6] / (lb**2 - lir**2) + a[7] * rb**2)
    return np.sqrt((1 + 2 * rhs) / (1 - rhs))

def n_silica(lam_nm):
    """Fused silica, Malitson 1965 (Sellmeier, wavelength in um)."""
    l2 = (np.asarray(lam_nm, float) / 1000.0) ** 2
    B, C = (0.6961663, 0.4079426, 0.8974794), (0.0684043, 0.1162414, 9.896161)
    return np.sqrt(1 + sum(b * l2 / (l2 - c**2) for b, c in zip(B, C)))

class GoldTable:
    """Complex index of gold interpolated from the Olmon table """
    def __init__(self, path):
        p = Path(path)
        p = p if p.is_absolute() else (HERE / p)
        if not p.exists():
            raise SystemExit(f"Gold table not found: {p}\n  Download it from refractiveindex.info (Au, Olmon et al. 2012).")
        w, n, k = E.load_nk_file(p)
        lam = HC_EV_NM / w
        o = np.argsort(lam)
        self.lam, self.n, self.k, self.name = lam[o], n[o], k[o], p.name
    def __call__(self, lam_nm):
        lam_nm = np.asarray(lam_nm, float)
        if lam_nm.min() < self.lam.min() or lam_nm.max() > self.lam.max():
            raise ValueError("wavelength outside the gold table")
        return np.interp(lam_nm, self.lam, self.n) + 1j * np.interp(lam_nm, self.lam, self.k)

# Photoswitch layer

class Photoswitch:
    def __init__(self, mc=(512.0, 4.5e4, 0.35), sp=(330.0, 1.0e4, 0.5)):
        self.mc, self.sp = mc, sp          # (lambda0 nm, eps_max M^-1 cm^-1, FWHM eV)

    @staticmethod
    def lorentz(lam_nm, band, conc_M, n_bg):
        lam0, epsmax, fwhm = band
        w, w0 = HC_EV_NM / np.asarray(lam_nm, float), HC_EV_NM / lam0
        kmax = np.log(10) * epsmax * conc_M * (lam0 * 1e-7) / (4 * np.pi)    # lambda0 in cm
        e2max = 2 * n_bg * kmax
        f = e2max * fwhm / w0
        return f * w0**2 / (w0**2 - w**2 - 1j * fwhm * w)

    def eps_gap(self, lam_nm, conc_M, x_mc):
        nb = n_water(lam_nm)
        return (nb**2 + self.lorentz(lam_nm, self.mc, x_mc * conc_M, nb)
                + self.lorentz(lam_nm, self.sp, (1 - x_mc) * conc_M, nb))

# Transfer matrix (with normal incidence)

def tmm_normal(lam_nm, n_list, d_list):
    """n_list: complex indices [incident, layer1..layerN, exit] (each broadcastable to the output shape)
    d_list: thicknesses (nm) of the N inner layers (scalars or arrays, e.g. gap values).
    Returns dict with r, t, R, T and A (list, absorbed fraction per inner layer)"""
    lam = np.asarray(lam_nm, float)
    k0 = 2 * np.pi / lam
    shape = np.broadcast(lam, *n_list, *d_list).shape
    n = [np.broadcast_to(np.asarray(x, complex), shape) for x in n_list]
    d = [np.broadcast_to(np.asarray(x, float), shape) for x in d_list]
    N = len(d)
    A_, B_ = [None] * (N + 2), [None] * (N + 2)
    A_[N + 1], B_[N + 1] = np.ones(shape, complex), np.zeros(shape, complex)    # exit medium, forward only
    for j in range(N, -1, -1):                       # back-propagate through interfaces
        S = A_[j + 1] + B_[j + 1]
        D = n[j + 1] * (A_[j + 1] - B_[j + 1])
        a_r, b_r = 0.5 * (S + D / n[j]), 0.5 * (S - D / n[j])     # amplitudes at the right edge of layer j
        if j == 0:
            A_[0], B_[0] = a_r, b_r
        else:
            ph = np.exp(1j * n[j] * k0 * d[j - 1])
            A_[j], B_[j] = a_r / ph, b_r * ph                     # amplitudes at the left edge of layer j
    r, t = B_[0] / A_[0], 1.0 / A_[0]
    R = np.abs(r) ** 2
    T = np.real(n[N + 1]) / np.real(n[0]) * np.abs(t) ** 2
    A = []
    for j in range(1, N + 1):
        # exact integral of |a e^{i kap z} + b e^{-i kap z}|^2 over the layer, kap = n k0 (complex)
        a, b = A_[j] / A_[0], B_[j] / A_[0]
        kap = n[j] * k0
        kr, ki, dj = np.real(kap), np.imag(kap), d[j - 1]
        def _int_exp(c):                                   # int_0^d e^{c z} dz, safe for c -> 0
            c = np.asarray(c, complex)
            small = np.abs(c * dj) < 1e-8
            return np.where(small, dj, (np.exp(c * dj) - 1.0) / np.where(small, 1.0, c))
        integ = (np.abs(a) ** 2 * np.real(_int_exp(-2 * ki)) + np.abs(b) ** 2 * np.real(_int_exp(2 * ki))
                 + 2 * np.real(a * np.conj(b) * _int_exp(2j * kr)))
        A.append(np.real(k0 / np.real(n[0])) * np.imag(n[j] ** 2) * integ)
    return {"r": r, "t": t, "R": R, "T": T, "A": A}

# The cavity

class CavityOptics:
    def __init__(self, gold_top, gold_bottom, switch, d_bottom=20.0, d_top=30.0):
        self.gt, self.gb, self.sw = gold_top, gold_bottom, switch
        self.db, self.dt = d_bottom, d_top

    def spectra(self, lam_nm, L_nm, conc_M=0.0, x_mc=1.0):
        lam = np.asarray(lam_nm, float)
        L = np.asarray(L_nm, float)
        lam2, L2 = (lam[None, :], L[:, None]) if L.ndim else (lam, L)
        eg = self.sw.eps_gap(lam2, conc_M, x_mc)
        n_list = [n_silica(lam2), self.gb(lam2), np.sqrt(eg), self.gt(lam2), n_water(lam2)]
        res = tmm_normal(lam2, n_list, [self.db, L2, self.dt])
        res["A_gap"], res["A_gold"] = res["A"][1], res["A"][0] + res["A"][2]
        return res

def dips_eV(lam_nm, R, window=(1.4, 3.1)):
    """Local minima of R on an energy axis inside window, sorted by energy."""
    E_ = HC_EV_NM / lam_nm
    o = np.argsort(E_); E_, R = E_[o], R[o]
    i = np.where((R[1:-1] < R[:-2]) & (R[1:-1] < R[2:]))[0] + 1
    i = i[(E_[i] > window[0]) & (E_[i] < window[1])]
    return E_[i], R[i]

def resonant_gap(cav, lam0, L_grid=np.arange(60.0, 260.0, 0.25), lam=np.arange(400.0, 900.0, 0.5)):
    """Gap whose empty-cavity reflectance dip sits at lam0 (fundamental mode)."""
    R = cav.spectra(lam, L_grid)["R"]
    lam_dip = lam[np.argmin(R, axis=1)]
    i = np.argmin(np.abs(lam_dip - lam0))
    return L_grid[i], lam_dip

def cavity_linewidth_eV(cav, L, lam=np.arange(400.0, 900.0, 0.25), half_window=0.8):
    """FWHM (eV) of the empty-cavity reflectance dip at gap L, taken as 2 x the half width on the RED (low-energy)
    side: on the blue side gold's interband absorption (< ~520 nm) flattens R, so no clean half-depth exists."""
    R = cav.spectra(lam, L)["R"]
    E_ = HC_EV_NM / lam; o = np.argsort(E_); E_, R = E_[o], R[o]
    i = np.argmin(R)
    red = (E_ < E_[i]) & (E_ > E_[i] - half_window)
    half = 0.5 * (R[i] + R[red].max())
    left = np.where((R[:i] > half) & red[:i])[0]
    if len(left) == 0:
        return np.nan
    return 2.0 * (E_[i] - E_[left[-1]])

def rabi_splitting(cav, conc_M, L_center, half_range=25.0, window=0.6, lam=np.arange(400.0, 900.0, 0.5)):
    """Rabi splitting (eV): minimum separation, across gaps L_center +/- half_range, of the two reflectance dips
    that straddle the MC energy E0 within E0 +/- window. NaN when no straddling pair exists (weak coupling)."""
    E0 = HC_EV_NM / cav.sw.mc[0]
    L_grid = np.arange(L_center - half_range, L_center + half_range + 0.5, 1.0)
    R = cav.spectra(lam, L_grid, conc_M, 1.0)["R"]
    best = np.inf
    for row in R:
        Ed, _ = dips_eV(lam, row, window=(E0 - window, E0 + window))
        lo, hi = Ed[Ed < E0], Ed[Ed > E0]
        if len(lo) and len(hi):
            best = min(best, hi.min() - lo.max())
    return best if np.isfinite(best) else np.nan

# Module-3 link

def load_equilibrium(law="zeta_log"):
    p = DATA_DIR / "equilibrium_vs_salt.csv"
    if not p.exists():
        return None
    d = np.genfromtxt(p, delimiter=",", skip_header=1)
    sel = d[:, 0] == (1 if law == "zeta_log" else 0)
    d = d[sel]
    ok = np.isfinite(d[:, 6])
    return {"kbr": d[ok, 1], "L_eq": d[ok, 6], "sd": d[ok, 7]}

def jitter_average(cav, lam, L0, sd, conc_M, x_mc=1.0, npts=41):
    Ls = L0 + sd * np.linspace(-4, 4, npts)
    w = np.exp(-0.5 * ((Ls - L0) / sd) ** 2); w /= w.sum()
    res = cav.spectra(lam, Ls, conc_M, x_mc)
    return {k: (w[:, None] * res[k]).sum(0) for k in ("R", "T", "A_gap", "A_gold")}

# Time for the checks

def run_checks(cav, args):
    print("=" * 78); print("Optics_CS4 checks"); print("=" * 78)
    print(f"  Gold: flake = {cav.gt.name}, film = {cav.gb.name}")
    print(f"  [1] n_water(589 nm, 25 C) = {float(n_water(589.0)):.5f}  (IAPWS reference value 1.33250)")
    print(f"      n_silica(589 nm)      = {float(n_silica(589.3)):.5f}  (Malitson: 1.45846)")
    lam = np.array([500.0, 600.0])
    r = tmm_normal(lam, [n_silica(lam), n_water(lam)], [])
    Rf = np.abs((n_silica(lam) - n_water(lam)) / (n_silica(lam) + n_water(lam))) ** 2
    print(f"  [2] bare glass/water interface: TMM R / Fresnel R = {np.round(r['R'] / Rf, 8)}")
    lamv = np.arange(400.0, 900.0, 1.0)
    for c in (0.0, args.conc):
        res = cav.spectra(lamv, 130.0, c, 1.0)
        bal = res["R"] + res["T"] + sum(res["A"])
        print(f"  [3] energy balance R+T+sum(A) at c = {c:g} M: max |1 - total| = {np.max(np.abs(bal - 1)):.1e}")
    try:
        import tmm as _tmm
        ns = [n_silica(600.0), cav.gb(600.0), np.sqrt(cav.sw.eps_gap(600.0, args.conc, 1.0)), cav.gt(600.0), n_water(600.0)]
        ref = _tmm.coh_tmm("s", [complex(x) for x in ns], [np.inf, cav.db, 130.0, cav.dt, np.inf], 0.0, 600.0)
        mine = cav.spectra(np.array([600.0]), 130.0, args.conc, 1.0)
        print(f"  [4] vs 'tmm' package at 600 nm: R {float(mine['R'][0]):.6f} vs {ref['R']:.6f}, T {float(mine['T'][0]):.6f} vs {ref['T']:.6f}")
    except ImportError:
        print("  [4] 'tmm' package not installed (pip install tmm): cross-check skipped")
    # Munkhbat et al. Nature 2021 dimers: two ~30 nm flakes in aqueous CTAB solution (water index); dips ~528/578/626 nm
    meas = {125.0: 528.0, 148.0: 578.0, 170.0: 626.0}
    lamm = np.arange(450.0, 750.0, 0.25)
    out = []
    for L, dip in meas.items():
        nb = n_water(lamm)          # CTAB solution at sub-mM concentration = water
        rr = tmm_normal(lamm, [nb, cav.gt(lamm), nb, cav.gt(lamm), nb], [30.0, L, 30.0])["R"]
        out.append((L, dip, lamm[np.argmin(rr)]))
    print("  [5] Munkhbat 2021 dimers (gap -> measured dip vs computed dip):",
          ", ".join(f"{L:.0f} nm: {m:.0f} vs {c:.0f}" for L, m, c in out))
    one_mM = Photoswitch.lorentz(np.array([cav.sw.mc[0]]), cav.sw.mc, 1e-3, 1.0)
    k = np.imag(np.sqrt(1.0 + one_mM))[0]
    absorb = 4 * np.pi * k / (cav.sw.mc[0] * 1e-7) / np.log(10)          # absorbance per cm
    print(f"  [6] Beer-Lambert: 1 mM MC, 1 cm -> absorbance {absorb:.2f} (target eps_max*c*l = {cav.sw.mc[1] * 1e-3:.2f})")
    print("=" * 78)
    return out

# Generating the result images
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
        ax.text(-0.18, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=9)

def fig_validation(cav, munkhbat, args, outdir):
    plt = _style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    lamm = np.arange(450.0, 750.0, 0.5)
    cols = ["#9ecae1", "#4292c6", "#08519c"]
    for (L, m, c), col in zip(munkhbat, cols):
        nb = n_water(lamm)          # CTAB solution at sub-mM concentration = water
        rr = tmm_normal(lamm, [nb, cav.gt(lamm), nb, cav.gt(lamm), nb], [30.0, L, 30.0])["R"]
        a.plot(lamm, rr, color=col, lw=1.4, label=f"L = {L:.0f} nm")
        a.axvline(m, color=col, ls=":", lw=1.0)
    a.set_xlabel("wavelength (nm)"); a.set_ylabel("reflectance")
    a.set_title("Dips vs Munkhbat 2021 (dotted = measured)"); a.legend(loc="upper left")
    lamv = np.arange(400.0, 900.0, 1.0)
    res = cav.spectra(lamv, 130.0, args.conc, 1.0)
    bal = np.abs(res["R"] + res["T"] + sum(res["A"]) - 1)
    b.semilogy(lamv, np.maximum(bal, 1e-17), color="0.3", lw=1.2)
    b.set_xlabel("wavelength (nm)"); b.set_ylabel("|1 − (R + T + ΣA)|")
    b.set_title(f"Energy balance, loaded cavity ({args.conc:g} M MC)")
    _letters((a, b)); fig.subplots_adjust(wspace=0.35)
    p = Path(outdir) / "09_optics_validation.png"; fig.savefig(p); plt.close(fig); return p

def fig_maps(cav, args, outdir):
    plt = _style()
    lam = np.arange(420.0, 820.0, 1.0); L = np.arange(70.0, 230.0, 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    E0 = HC_EV_NM / cav.sw.mc[0]
    for ax, c, title in ((axes[0], 0.0, "Empty cavity"), (axes[1], args.conc, f"{args.conc:g} M merocyanine")):
        R = cav.spectra(lam, L, c, 1.0)["R"]
        im = ax.pcolormesh(HC_EV_NM / lam, L, R, shading="auto", cmap="magma", vmin=0, vmax=R.max())
        ax.axvline(E0, color="w", ls="--", lw=0.8)
        ax.set_xlabel("photon energy (eV)"); ax.set_title(title)
    axes[0].set_ylabel("gap L (nm)")
    fig.colorbar(im, ax=axes, label="reflectance", shrink=0.9)
    _letters(axes)
    p = Path(outdir) / "10_reflectance_maps.png"; fig.savefig(p); plt.close(fig); return p

def fig_rabi(conc, rabi, gam_c, eq, tuning, cav, outdir):
    plt = _style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ok = np.isfinite(rabi)
    a.loglog(conc[ok], 1e3 * rabi[ok], "o-", color="#08519c", ms=3, lw=1.2, label="dip separation (TMM)")
    if ok.sum() >= 3:
        sl = np.exp(np.mean(np.log(rabi[ok]) - 0.5 * np.log(conc[ok])))
        a.loglog(conc, 1e3 * sl * np.sqrt(conc), color="0.5", ls="--", lw=1.0, label=r"$\propto\sqrt{c}$")
    thr = 0.5 * (gam_c + cav.sw.mc[2])
    a.axhline(1e3 * thr, color="#d95f02", lw=1.0)
    a.text(conc[0], 1e3 * thr * 1.12, "strong-coupling threshold", fontsize=7, color="#d95f02")
    a.set_xlabel("merocyanine concentration (M)"); a.set_ylabel("dip splitting (meV)")
    a.set_title("Splitting vs concentration (Rabi only above line)"); a.legend(loc="lower right")
    if eq is not None:
        b.plot(eq["kbr"], tuning, color="#08519c", lw=1.4, label="empty-cavity dip at L$_{eq}$")
        b.axhline(cav.sw.mc[0], color="#d95f02", ls="--", lw=1.0, label=f"MC band ({cav.sw.mc[0]:.0f} nm)")
        b.set_xscale("log"); b.set_xlabel("[KBr] (mM)"); b.set_ylabel("cavity resonance (nm)")
        b.set_xticks([0.1, 0.2, 0.5, 1.0]); b.set_xticklabels(["0.1", "0.2", "0.5", "1"])
        b.set_title("Salt tunes the cavity onto the dye"); b.legend(loc="upper right")
    else:
        b.text(0.5, 0.5, "run DoubleLayer_CS3.py first", ha="center", transform=b.transAxes); b.axis("off")
    _letters((a, b)); fig.subplots_adjust(wspace=0.35)
    p = Path(outdir) / "11_rabi_and_salt_tuning.png"; fig.savefig(p); plt.close(fig); return p

def fig_isomer_jitter(cav, L_res, sd, args, outdir):
    plt = _style()
    lam = np.arange(420.0, 820.0, 1.0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for x, col in zip((0.0, 0.25, 0.5, 0.75, 1.0), ("#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c")):
        a.plot(lam, cav.spectra(lam, L_res, args.conc, x)["R"], color=col, lw=1.3, label=f"MC fraction {x:g}")
    a.axvline(cav.sw.mc[0], color="0.6", ls=":", lw=0.8)
    a.set_xlabel("wavelength (nm)"); a.set_ylabel("reflectance")
    a.set_title(f"Isomerisation switches the coupling (L = {L_res:.0f} nm)"); a.legend(loc="upper left")
    sharp = cav.spectra(lam, L_res, args.conc, 1.0)
    avg = jitter_average(cav, lam, L_res, sd, args.conc, 1.0)
    b.plot(lam, sharp["R"], color="#08519c", lw=1.3, label="R, fixed gap")
    b.plot(lam, avg["R"], color="#08519c", lw=1.3, ls="--", label=f"R, jitter σ$_L$ = {sd:.1f} nm")
    b.plot(lam, sharp["A_gap"], color="#d95f02", lw=1.3, label="absorbed in gap (molecules)")
    b.plot(lam, avg["A_gap"], color="#d95f02", lw=1.3, ls="--")
    b.set_xlabel("wavelength (nm)"); b.set_ylabel("fraction of incident light")
    b.set_title("Thermal jitter blurs the spectrum"); b.legend(loc="upper right")
    _letters((a, b)); fig.subplots_adjust(wspace=0.35)
    p = Path(outdir) / "12_isomer_and_jitter.png"; fig.savefig(p); plt.close(fig); return p

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Optics of the photoswitch-loaded Casimir cavity")
    ap.add_argument("--gold-top", default="Olmon-sc.csv")
    ap.add_argument("--gold-bottom", default=None, help="default: Olmon-ev.csv if present, else the --gold-top table")
    ap.add_argument("--conc", type=float, default=0.2, help="total photoswitch concentration (M) for maps and spectra")
    ap.add_argument("--mc-lambda", type=float, default=512.0); ap.add_argument("--mc-eps", type=float, default=4.5e4)
    ap.add_argument("--fwhm", type=float, default=0.35, help="MC band FWHM (eV)")
    ap.add_argument("--law", default="zeta_log", choices=["zeta_log", "const_sigma"], help="module-3 law for L_eq(KBr)")
    ap.add_argument("--outdir", default=str(OUTPUT_DIR)); ap.add_argument("--datadir", default=str(DATA_DIR))
    a = ap.parse_args()
    for d in (a.outdir, a.datadir):
        Path(d).mkdir(parents=True, exist_ok=True)
    gt = GoldTable(a.gold_top)
    gb_path = a.gold_bottom or ("Olmon-ev.csv" if (HERE / "Olmon-ev.csv").exists() else a.gold_top)
    gb = GoldTable(gb_path)
    if gb_path == a.gold_top:
        print("Note: no Olmon-ev.csv found, the bottom film uses the single-crystal table too.")
    sw = Photoswitch(mc=(a.mc_lambda, a.mc_eps, a.fwhm))
    cav = CavityOptics(gt, gb, sw)
    munk = run_checks(cav, a)

    L_res, _ = resonant_gap(cav, sw.mc[0])
    gam_c = cavity_linewidth_eV(cav, L_res)
    conc = np.geomspace(1e-3, 1.0, 13)
    rabi = np.array([rabi_splitting(cav, c, L_res) for c in conc])
    thr = 0.5 * (gam_c + sw.mc[2])
    above = conc[np.isfinite(rabi) & (rabi > thr)]
    print(f"Resonant gap for the MC band ({sw.mc[0]:.0f} nm): L = {L_res:.2f} nm; empty-cavity linewidth {1e3 * gam_c:.0f} meV")
    print(f"Strong-coupling threshold (gamma_cav + gamma_MC)/2 = {1e3 * thr:.0f} meV")
    for c, r in zip(conc, rabi):
        if not np.isfinite(r):
            print(f"   c = {c:8.4f} M   no split dips (weak coupling)")
        elif r > thr:
            print(f"   c = {c:8.4f} M   Rabi splitting = {1e3 * r:7.1f} meV  (above threshold: strong coupling. Yeah)")
        else:
            print(f"   c = {c:8.4f} M   dip splitting  = {1e3 * r:7.1f} meV  (below threshold: I repeat: this is NOT a Rabi splitting)")
    print(f"Strong coupling reached from c ~ {above.min():.3g} M" if len(above) else "Strong coupling not reached up to 1 M")

    eq = load_equilibrium(a.law)
    sd, tuning = 2.0, None
    if eq is not None:
        lam = np.arange(400.0, 900.0, 0.5)
        tuning = lam[np.argmin(cav.spectra(lam, eq["L_eq"])["R"], axis=1)]
        i = np.argmin(np.abs(eq["L_eq"] - L_res))
        sd = float(np.interp(L_res, eq["L_eq"][::-1], eq["sd"][::-1]))
        kbr_res = float(np.interp(L_res, eq["L_eq"][::-1], eq["kbr"][::-1]))
        print(f"Module-3 link ({a.law}): KBr ~ {kbr_res:.3f} mM puts L_eq at {L_res:.1f} nm; thermal sigma_L there = {sd:.2f} nm")
    else:
        print("No 'Casimir Data/equilibrium_vs_salt.csv' found: jitter set to 2.0 nm; run the DoubleLayer_CS3 script for the salt link")

    lam = np.arange(400.0, 900.0, 1.0)
    sharp = cav.spectra(lam, L_res, a.conc, 1.0); avg = jitter_average(cav, lam, L_res, sd, a.conc, 1.0)
    table = Path(a.datadir) / "optics_resonant_cavity.csv"
    np.savetxt(table, np.column_stack([lam, sharp["R"], sharp["T"], sharp["A_gap"], sharp["A_gold"],
                                       avg["R"], avg["A_gap"]]), delimiter=",", comments="",
               header=f"lambda_nm,R,T,A_gap,A_gold,R_jitter,A_gap_jitter  (L = {L_res:.2f} nm, c = {a.conc} M, x_MC = 1, sigma_L = {sd:.2f} nm)")
    made = [fig_validation(cav, munk, a, a.outdir), fig_maps(cav, a, a.outdir),
            fig_rabi(conc, rabi, gam_c, eq, tuning, cav, a.outdir), fig_isomer_jitter(cav, L_res, sd, a, a.outdir), table]
    print("Written:"); [print("  ", p) for p in made]

if __name__ == "__main__":
    main()

print("Done, dude")