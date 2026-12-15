"""
Lifshitz_CS2.py  --  Casimir-Lifshitz free energy and pressure of the self-assembled gold cavity (step 1b)

Needs Electrostatics_CS1.py (the eps(i xi) module) in the SAME folder; it is imported as E.

Run:   python Lifshitz_CS2.py                              -> checks, figures 04-05, data table
       python Lifshitz_CS2.py --gold-top Olmon-sc.csv --gold-bottom Olmon-ev.csv --kbr 0.3
Figures -> "Casimir Images/"   data -> "Casimir Data/"   (both created next to this file)

GEOMETRY (bottom -> top), defaults after Hoskova et al. PNAS 2025 / Munkhbat et al. Nature 2021:
    glass  |  Au film, evaporated, d_b = 20 nm  |  electrolyte gap L  |  Au flake, single crystal, d_t = 30 nm  |  electrolyte
    (2 nm Cr adhesion layer and the CTAB monolayer are neglected.)

PHYSICS
  Lifshitz free energy per unit area (Matsubara sum, T > 0):
     F(L) = (k_B T / 2 pi) sum'_{n>=0} int_0^inf k dk sum_{p=TE,TM} ln[1 - R_b^p R_t^p exp(-2 q_m L)]
  with xi_n = 2 pi n k_B T / hbar, q_j = sqrt(k^2 + eps_j(i xi_n) xi_n^2 / c^2), the prime = weight 1/2 on n = 0.
  Pressure (analytic derivative, negative = attractive):
     P(L) = -dF/dL = -(k_B T / pi) sum'_n int_0^inf k dk sum_p q_m R_b R_t e^{-2 q_m L} / (1 - R_b R_t e^{-2 q_m L})
  Interface coefficients on the imaginary axis (wave in i reflected by j):
     r_ij^TE = (q_i - q_j)/(q_i + q_j)        r_ij^TM = (eps_j q_i - eps_i q_j)/(eps_j q_i + eps_i q_j)
  Thin film f (thickness d) on substrate s, seen from medium m (Airy summation):
     R = (r_mf + r_fs e^{-2 q_f d}) / (1 + r_mf r_fs e^{-2 q_f d})
  Bottom mirror: m = electrolyte, f = Au (evaporated), s = glass.  Top mirror: f = Au (single crystal), s = electrolyte.

  Zero-frequency (n = 0) term, the subtle part:
     Drude gold: TE term = 0, TM term has R = 1 at both mirrors.
     'unscreened': F0 = -k_B T zeta(3) / (16 pi L^2)  (exact closed form)
     'screened'  : ions screen the static field, q_m -> sqrt(k^2 + kappa_D^2):
                   F0 = (k_B T / 4 pi) int_{kappa_D}^inf q dq ln(1 - e^{-2 q L})   (decays ~ e^{-2 kappa_D L})
     'drop'      : omit it.   n >= 1 terms are NOT affected by the ions (their frequencies are far above ionic response).
  Debye length: lambda_D = sqrt(eps_s eps0 k_B T / (2 N_A I e^2)), I = [KBr] + [CTAB] (1:1 salts), eps_s = water eps(0).

NUMERICS (no FFT; three quadratures/sums)
  * Matsubara sum truncated where exp(-2 q_m L_min) < tol  (E.n_matsubara_needed).
  * k-integral: substitute q = q_m(0) + t/(2L) and use Gauss-Laguerre in t (weight e^-t), N = 80 by default;
    convergence and a scipy.quad cross-check are printed by run_checks().
  * Gold eps(i xi) from Olmon tables by Kramers-Kronig, with the >4.13 eV oscillator tail rescaled to meet the
    data at the junction ("tail matching"), or from the Drude+interband presets of Electrostatics_CS1.

UNITS: energies eV, lengths nm internally; outputs F in J/m^2 and P in Pa.
"""
import sys
import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import Electrostatics_CS1 as E          # eps(i xi) module (step 1a)

OUTPUT_DIR = HERE / "Casimir Images"
DATA_DIR = HERE / "Casimir Data"
EV_NM2_TO_J_M2 = 0.1602176634           # 1 eV/nm^2 in J/m^2
EV_NM3_TO_PA = 1.602176634e8            # 1 eV/nm^3 in Pa
ZETA3 = 1.2020569031595942
E_CHARGE, EPS0, KB_J, N_A = 1.602176634e-19, 8.8541878128e-12, 1.380649e-23, 6.02214076e23

# ------------------------------------------------------------------ helpers
def debye_length_nm(I_mM, T=E.T_DEFAULT, eps_static=None):
    """Debye length in nm for a 1:1 electrolyte of ionic strength I (mM = mol/m^3)."""
    if eps_static is None:
        eps_static = float(E.eps_water_fiedler(0.0))
    return 1e9 * np.sqrt(eps_static * EPS0 * KB_J * T / (2.0 * I_mM * N_A * E_CHARGE**2))

def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else (HERE / p).resolve()

def eps_gold_tab_matched(xi, table, below_preset):
    """KK of tabulated eps2 = 2nk; Olmon Drude below the table; Decca oscillator eps2 above it,
    rescaled so that it meets the table at its last point (removes the junction jump)."""
    w_tab, n_tab, k_tab = table
    e2_tab = 2.0 * n_tab * k_tab
    w = E.kk_grid()
    e2 = np.imag(E.eps_gold_osc_realaxis(w))
    ratio = e2_tab[-1] / float(np.imag(E.eps_gold_osc_realaxis(np.array([w_tab[-1]])))[0])
    hi, low = w > w_tab[-1], w < w_tab[0]
    e2[hi] *= ratio
    Wp, gam = E.GOLD_DRUDE[below_preset]
    e2[low] = Wp**2 * gam / (w[low] * (w[low]**2 + gam**2))
    mid = ~hi & ~low
    e2[mid] = np.interp(w[mid], w_tab, e2_tab)
    return E.kk_imag_axis(w, e2, xi), ratio

# ------------------------------------------------------------------ cavity model
@dataclass
class Cavity:
    T: float = E.T_DEFAULT
    d_bottom_nm: float = 20.0            # evaporated gold film on glass
    d_top_nm: float = 30.0               # floating single-crystal flake
    gold_bottom: str = "olmon_ev"        # preset name in E.GOLD_DRUDE, or path to an Olmon table (CSV/TXT/YAML)
    gold_top: str = "olmon_sc"
    water: str = "fiedler2020"           # 'fiedler2020' | 'parsegian2006' | 'const:<eps>' (validation)
    substrate: str = "silica_placeholder"   # 'silica_placeholder' | 'water' | 'gold' (thick bottom gold)
    kbr_mM: float = 0.30
    ctab_mM: float = 0.05
    zero_freq: str = "screened"          # 'screened' | 'unscreened' | 'drop'
    size_effect: bool = False            # thin-film damping on presets (gamma + hbar v_F / d)
    ideal_metal: bool = False            # validation: |R| = 1 for both polarisations at every n
    n_laguerre: int = 80
    tol: float = 1e-10

    @property
    def ionic_strength_mM(self):
        return self.kbr_mM + self.ctab_mM

    # -------------------------------------------------------- material response at the Matsubara frequencies
    def _water(self, xi):
        if self.water.startswith("const:"):
            return np.full_like(np.asarray(xi, float), float(self.water.split(":")[1]))
        return E.eps_water(xi, self.water)

    def _gold(self, source, xi, d):
        if source in E.GOLD_DRUDE:
            return E.eps_gold(xi, source, thickness_nm=d if self.size_effect else None)
        p = resolve(source)
        if not p.exists():
            raise SystemExit(f"Gold table not found: {p}")
        stem = p.stem.lower()
        preset = "olmon_ev" if "ev" in stem else "olmon_ts" if "ts" in stem else "olmon_sc"
        eps, self._tail_ratio = eps_gold_tab_matched(xi, E.load_nk_file(p), preset)
        return eps

    def prepare(self, L_min_nm):
        n_max, _ = E.n_matsubara_needed(L_min_nm, self.T, tol=self.tol)
        n = np.arange(1, n_max + 1)
        self.xi = E.matsubara(n, self.T)                     # eV
        self.eps_w = self._water(self.xi)
        self.eps_b = self._gold(self.gold_bottom, self.xi, self.d_bottom_nm)
        self.eps_t = self._gold(self.gold_top, self.xi, self.d_top_nm)
        if self.substrate == "silica_placeholder":
            self.eps_s = E.eps_silica_placeholder(self.xi)
        elif self.substrate == "water":
            self.eps_s = self.eps_w.copy()
        elif self.substrate == "gold":
            self.eps_s = self.eps_b.copy()
        else:
            raise ValueError(self.substrate)
        self.kT = E.KB_EV * self.T
        self.lambda_D = debye_length_nm(self.ionic_strength_mM, self.T)
        return self

    # -------------------------------------------------------- reflection coefficients
    @staticmethod
    def _film_R(qm, qf, qs, em, ef, es, d):
        ex = np.exp(-2.0 * qf * d)
        r1te, r2te = (qm - qf) / (qm + qf), (qf - qs) / (qf + qs)
        r1tm, r2tm = (ef * qm - em * qf) / (ef * qm + em * qf), (es * qf - ef * qs) / (es * qf + ef * qs)
        Rte = (r1te + r2te * ex) / (1.0 + r1te * r2te * ex)
        Rtm = (r1tm + r2tm * ex) / (1.0 + r1tm * r2tm * ex)
        return Rte, Rtm

    def reflections(self, q, n_idx=slice(None)):
        """R_bottom, R_top (TE, TM) at in-medium wavevector q [1/nm]; q has shape (n, ...)."""
        xi = self.xi[n_idx]
        sh = (-1,) + (1,) * (q.ndim - 1)
        k0sq = (xi / E.HC_EV_NM).reshape(sh) ** 2
        ew, eb, et, es = (a[n_idx].reshape(sh) for a in (self.eps_w, self.eps_b, self.eps_t, self.eps_s))
        qb = np.sqrt(q**2 + (eb - ew) * k0sq)
        qt = np.sqrt(q**2 + (et - ew) * k0sq)
        qs = np.sqrt(q**2 + (es - ew) * k0sq)
        Rb = self._film_R(q, qb, qs, ew, eb, es, self.d_bottom_nm)
        Rt = self._film_R(q, qt, q, ew, et, ew, self.d_top_nm)      # flake sits in electrolyte on both sides
        return Rb, Rt

    # -------------------------------------------------------- free energy and pressure
    def compute(self, L_nm):
        """Return dict with F [J/m^2], P [Pa] and the n = 0 parts, for gap(s) L_nm."""
        L = np.atleast_1d(np.asarray(L_nm, float))
        if not hasattr(self, "xi"):
            self.prepare(L.min())
        t, wts = np.polynomial.laguerre.laggauss(self.n_laguerre)
        T3, W3, L3 = t[None, :, None], wts[None, :, None], L[None, None, :]
        qm0 = (np.sqrt(self.eps_w) * self.xi / E.HC_EV_NM)[:, None, None]
        q = qm0 + T3 / (2.0 * L3)                                         # (n, t, L)
        damp = np.exp(-2.0 * qm0 * L3)                                    # e^{-2 q_m(0) L}
        F_sum = np.zeros(L.shape); P_sum = np.zeros(L.shape)
        if self.ideal_metal:
            pols = [np.ones_like(q), np.ones_like(q)]
        else:
            (Rbte, Rbtm), (Rtte, Rttm) = self.reflections(q)
            pols = [Rbte * Rtte, Rbtm * Rttm]
        for X in pols:
            Y = X * damp                                                  # so that X e^{-2qL} = Y e^{-t}
            # e^t ln(1 - Y e^-t), written without overflow for large t
            big = T3 > 40.0
            gF = np.where(big, -Y * (1.0 + 0.5 * Y * np.exp(-np.minimum(T3, 700.0))),
                          np.exp(np.minimum(T3, 40.0)) * np.log1p(-Y * np.exp(-T3)))
            gP = Y / (1.0 - Y * np.exp(-T3))                              # e^t * Y e^-t / (1 - Y e^-t)
            F_sum += np.sum(W3 * q * gF, axis=(0, 1)) / (2.0 * L)
            P_sum += np.sum(W3 * q**2 * gP, axis=(0, 1)) / (2.0 * L)
        F_n = self.kT / (2.0 * np.pi) * F_sum                             # eV/nm^2
        P_n = -self.kT / np.pi * P_sum                                    # eV/nm^3
        F0, P0 = self.zero_frequency(L)
        return {"L_nm": L,
                "F": (F_n + F0) * EV_NM2_TO_J_M2, "P": (P_n + P0) * EV_NM3_TO_PA,
                "F0": F0 * EV_NM2_TO_J_M2, "P0": P0 * EV_NM3_TO_PA,
                "n_max": len(self.xi)}

    def zero_frequency(self, L):
        """n = 0 term (weight 1/2 already included). Returns F0 [eV/nm^2], P0 [eV/nm^3]."""
        kT = self.kT
        if self.ideal_metal:                      # both polarisations reflect perfectly, unscreened
            return -2 * kT * ZETA3 / (16 * np.pi * L**2), -2 * kT * ZETA3 / (8 * np.pi * L**3)
        if self.zero_freq == "drop":
            return np.zeros_like(L), np.zeros_like(L)
        if self.zero_freq == "unscreened":
            return -kT * ZETA3 / (16 * np.pi * L**2), -kT * ZETA3 / (8 * np.pi * L**3)
        kap = 1.0 / self.lambda_D                 # screened: q from kappa_D to infinity
        t, wts = np.polynomial.laguerre.laggauss(self.n_laguerre)
        T2, W2, L2 = t[:, None], wts[:, None], L[None, :]
        q = kap + T2 / (2.0 * L2)
        Y = np.exp(-2.0 * kap * L2)
        gF = np.where(T2 > 40.0, -Y * (1.0 + 0.5 * Y * np.exp(-np.minimum(T2, 700.0))),
                      np.exp(np.minimum(T2, 40.0)) * np.log1p(-Y * np.exp(-T2)))
        gP = Y / (1.0 - Y * np.exp(-T2))
        F0 = kT / (4.0 * np.pi) * np.sum(W2 * q * gF, axis=0) / (2.0 * L)
        P0 = -kT / (2.0 * np.pi) * np.sum(W2 * q**2 * gP, axis=0) / (2.0 * L)
        return F0, P0

def ideal_pressure_Pa(L_nm, n_medium=1.333):
    """T = 0 perfect-conductor pressure in a medium of index n: -pi^2 hbar c / (240 n L^4)."""
    L = np.asarray(L_nm, float)
    return -np.pi**2 * E.HC_EV_NM / (240.0 * n_medium * L**4) * EV_NM3_TO_PA

# ------------------------------------------------------------------ checks
def run_checks(base):
    print("=" * 76)
    print("Lifshitz_CS2 checks")
    print("=" * 76)
    print(f"  T = {base.T} K;  I = {base.kbr_mM} mM KBr + {base.ctab_mM} mM CTAB = {base.ionic_strength_mM:.3f} mM;  "
          f"lambda_D = {debye_length_nm(base.ionic_strength_mM, base.T):.2f} nm")
    Ls = np.array([50.0, 100.0, 150.0, 200.0])

    # 1. ideal-metal limit vs closed form (constant-index medium)
    ideal = replace(base, ideal_metal=True, water="const:1.776889").prepare(Ls.min())
    r = ideal.compute(Ls)["P"] / ideal_pressure_Pa(Ls, 1.333)
    print("  [1] ideal metal / closed form  -pi^2 hbar c/(240 n L^4)  at L = 50,100,150,200 nm:", np.round(r, 5),
          " (target 1; tiny excess = thermal correction)")

    # 2. Gauss-Laguerre convergence
    ref = replace(base, n_laguerre=100).prepare(Ls.min()).compute(Ls)["P"]
    for N in (20, 40, 80):
        p = replace(base, n_laguerre=N).prepare(Ls.min()).compute(Ls)["P"]
        print(f"  [2] Laguerre N={N:3d} vs N=100, max rel diff: {np.max(np.abs(p / ref - 1)):.1e}")

    # 3. independent cross-check of single Matsubara terms with scipy.quad
    try:
        from scipy.integrate import quad
        c = replace(base).prepare(Ls.min())
        L = 100.0
        for i in (0, 9, 49):
            q0 = np.sqrt(c.eps_w[i]) * c.xi[i] / E.HC_EV_NM
            def integrand(q, pol):
                (Rb, Rt) = c.reflections(np.array([[q]]), slice(i, i + 1))
                X = (Rb[pol] * Rt[pol]).item()
                e = np.exp(-2 * q * L)
                return q * q * X * e / (1 - X * e)
            val = sum(quad(integrand, q0, q0 + 60.0 / L, args=(p,), limit=200)[0] for p in (0, 1))
            t, w = np.polynomial.laguerre.laggauss(c.n_laguerre)
            qq = q0 + t / (2 * L)
            (Rb, Rt) = c.reflections(qq[None, :], slice(i, i + 1))
            lag = 0.0
            for p in (0, 1):
                Y = (Rb[p] * Rt[p])[0] * np.exp(-2 * q0 * L)
                lag += np.sum(w * qq**2 * Y / (1 - Y * np.exp(-t))) / (2 * L)
            print(f"  [3] term n={i + 1:3d}: Laguerre/quad - 1 = {lag / val - 1:.1e}")
    except ImportError:
        print("  [3] scipy not installed: skipped quad cross-check")

    # 4. Matsubara truncation
    a = replace(base, tol=1e-10).prepare(Ls.min()).compute(Ls)
    b = replace(base, tol=1e-16).prepare(Ls.min()).compute(Ls)
    print(f"  [4] Matsubara terms {a['n_max']} vs {b['n_max']}: max rel diff {np.max(np.abs(a['P'] / b['P'] - 1)):.1e}")

    # 5. pressure = -dF/dL (analytic derivative vs finite difference of F)
    h = 0.01
    c = replace(base).prepare(Ls.min() - h)
    fd = -(c.compute(Ls + h)["F"] - c.compute(Ls - h)["F"]) / (2 * h * 1e-9)
    print(f"  [5] P vs -dF/dL (finite diff), max rel diff: {np.max(np.abs(c.compute(Ls)['P'] / fd - 1)):.1e}")

    # 6. screened n = 0 term -> unscreened closed form as kappa -> 0
    s = replace(base, kbr_mM=1e-9, ctab_mM=0.0).prepare(Ls.min())
    u = replace(base, zero_freq="unscreened").prepare(Ls.min())
    print(f"  [6] screened n=0 at I->0 / closed form: {np.round(s.zero_frequency(Ls)[1] / u.zero_frequency(Ls)[1], 4)}")

    # 7. physics: size of the n = 0 term, screened vs unscreened
    full_u = replace(base, zero_freq="unscreened").prepare(Ls.min()).compute(Ls)
    full_s = replace(base, zero_freq="screened").prepare(Ls.min()).compute(Ls)
    print("  [7] n=0 share of |P|, unscreened (%):", np.round(100 * full_u["P0"] / full_u["P"], 2))
    print("      n=0 share of |P|, screened   (%):", np.array2string(100 * full_s["P0"] / full_s["P"], precision=1,
                                                                     formatter={'float_kind': lambda x: f'{x:.1e}'}))
    # 8. sensitivity at L = 150 nm
    L = np.array([150.0])
    p0 = full_s["P"][2]
    variants = {
        "Decca gold both mirrors": replace(base, gold_bottom="decca2007", gold_top="decca2007"),
        "water Parsegian 2006": replace(base, water="parsegian2006"),
        "thin-film size effect on": replace(base, size_effect=True),
        "substrate = water": replace(base, substrate="water"),
        "thick mirrors (2 um)": replace(base, d_bottom_nm=2000.0, d_top_nm=2000.0),
    }
    print(f"  [8] P(150 nm) baseline = {p0:.4f} Pa; relative change for:")
    for k, v in variants.items():
        print(f"      {k:28s} {v.prepare(L.min()).compute(L)['P'][0] / p0 - 1:+.3f}")
    print(f"  baseline / ideal(n=1.333) at 50,100,150,200 nm: {np.round(full_s['P'] / ideal_pressure_Pa(Ls), 3)}")
    print("=" * 76)
    return full_s

# ------------------------------------------------------------------ figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})
    return plt

def fig_pressure(base, outdir, L=np.geomspace(50, 300, 50), tag=""):
    """(a) |P(L)| for realistic and ideal mirrors; (b) reduction factor P/P_ideal for model variants."""
    plt = _style()
    res = {"baseline": base,
           "Decca gold, both mirrors": replace(base, gold_bottom="decca2007", gold_top="decca2007"),
           "water: Parsegian 2006": replace(base, water="parsegian2006"),
           "thin-film size effect": replace(base, size_effect=True),
           "thick mirrors (2 µm)": replace(base, d_bottom_nm=2000.0, d_top_nm=2000.0)}
    out = {k: v.prepare(L.min()).compute(L) for k, v in res.items()}
    Pid = ideal_pressure_Pa(L)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    a.loglog(L, -Pid, color="0.5", ls="--", lw=1.0, label="perfect mirrors, n = 1.333")
    a.loglog(L, -out["baseline"]["P"], color="#B8860B", lw=1.8, label="gold cavity (baseline)")
    a.set_xlabel("gap L (nm)"); a.set_ylabel("|Casimir pressure| (Pa)")
    a.set_title("Casimir attraction across the trapping range"); a.legend(loc="upper right")
    from matplotlib.ticker import NullFormatter
    a.set_xticks([50, 100, 200, 300]); a.set_xticklabels(["50", "100", "200", "300"])
    a.xaxis.set_minor_formatter(NullFormatter())
    styles = {"baseline": ("-", "#B8860B", 1.8), "Decca gold, both mirrors": ("--", "#B8860B", 1.1),
              "water: Parsegian 2006": ("-", "#1f6fb4", 1.1), "thin-film size effect": (":", "#7a4f00", 1.3),
              "thick mirrors (2 µm)": ("-.", "0.4", 1.1)}
    for k, (ls, col, lw) in styles.items():
        b.plot(L, out[k]["P"] / Pid, ls=ls, color=col, lw=lw, label=k)
    b.set_xscale("log"); b.set_xticks([50, 100, 200, 300]); b.set_xticklabels(["50", "100", "200", "300"])
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xlabel("gap L (nm)"); b.set_ylabel(r"$P / P_{ideal}$")
    b.set_title("Real gold gives ~half the ideal pressure"); b.legend(loc="upper left")
    for ax, l in ((a, "a"), (b, "b")):
        ax.text(-0.2, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.subplots_adjust(wspace=0.4)
    path = Path(outdir) / f"04_casimir_pressure{tag}.png"
    fig.savefig(path); plt.close(fig)
    return path

def fig_zero_frequency(base, outdir, L=np.geomspace(50, 300, 50), tag=""):
    """Share of the n = 0 term in |P|: unscreened vs screened at the KBr concentrations of Hoskova 2025."""
    plt = _style()
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    u = replace(base, zero_freq="unscreened").prepare(L.min()).compute(L)
    ax.semilogy(L, 100 * u["P0"] / u["P"], color="0.3", lw=1.6, label="unscreened (pure water)")
    for kbr, col in ((0.155, "#9ecae1"), (0.30, "#4292c6"), (0.80, "#08519c")):
        s = replace(base, kbr_mM=kbr, zero_freq="screened").prepare(L.min()).compute(L)
        lab = f"{kbr:g} mM KBr (λ$_D$ = {debye_length_nm(kbr + base.ctab_mM, base.T):.0f} nm)"
        ax.semilogy(L, 100 * s["P0"] / s["P"], color=col, lw=1.3, label=lab)
    ax.set_xlabel("gap L (nm)"); ax.set_ylabel("n = 0 share of |P| (%)")
    ax.set_title("Ions remove the thermal (n = 0) term")
    ax.set_ylim(1e-12, 100); ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=1)
    path = Path(outdir) / f"05_zero_frequency_screening{tag}.png"
    fig.savefig(path); plt.close(fig)
    return path

def save_table(base, datadir, L=np.arange(50.0, 300.5, 1.0), tag=""):
    r = base.prepare(L.min()).compute(L)
    path = Path(datadir) / f"lifshitz_baseline{tag}.csv"
    np.savetxt(path, np.column_stack([r["L_nm"], r["F"], r["P"], r["F0"], r["P0"]]), delimiter=",",
               header="L_nm,F_J_per_m2,P_Pa,F0_J_per_m2,P0_Pa", comments="")
    return path

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Lifshitz free energy / pressure of the gold Casimir cavity")
    ap.add_argument("--gold-top", default=None, help="preset or Olmon table for the flake (default: Olmon-sc.csv if present, else olmon_sc)")
    ap.add_argument("--gold-bottom", default=None, help="preset or Olmon table for the film (default: Olmon-ev.csv if present, else olmon_ev)")
    ap.add_argument("--water", default="fiedler2020", choices=["fiedler2020", "parsegian2006"])
    ap.add_argument("--kbr", type=float, default=0.30, help="KBr concentration, mM")
    ap.add_argument("--ctab", type=float, default=0.05, help="CTAB concentration, mM")
    ap.add_argument("--d-top", type=float, default=30.0); ap.add_argument("--d-bottom", type=float, default=20.0)
    ap.add_argument("--zero-freq", default="screened", choices=["screened", "unscreened", "drop"])
    ap.add_argument("--outdir", default=str(OUTPUT_DIR)); ap.add_argument("--datadir", default=str(DATA_DIR))
    a = ap.parse_args()
    top = a.gold_top or ("Olmon-sc.csv" if (HERE / "Olmon-sc.csv").exists() else "olmon_sc")
    bot = a.gold_bottom or ("Olmon-ev.csv" if (HERE / "Olmon-ev.csv").exists() else "olmon_ev")
    base = Cavity(gold_top=top, gold_bottom=bot, water=a.water, kbr_mM=a.kbr, ctab_mM=a.ctab,
                  d_top_nm=a.d_top, d_bottom_nm=a.d_bottom, zero_freq=a.zero_freq)
    print(f"Gold: flake = {top}, film = {bot}; water = {a.water}; substrate = {base.substrate}")
    for d in (a.outdir, a.datadir):
        Path(d).mkdir(parents=True, exist_ok=True)
    run_checks(base)
    # default settings write the plain file names; any other run gets a tag so it never overwrites the baseline
    default = (a.kbr == 0.30 and a.ctab == 0.05 and a.zero_freq == "screened" and a.water == "fiedler2020"
               and a.d_top == 30.0 and a.d_bottom == 20.0 and a.gold_top is None and a.gold_bottom is None)
    tag = "" if default else f"_kbr{a.kbr:g}_ctab{a.ctab:g}_{a.zero_freq}_{a.water}_dt{a.d_top:g}_db{a.d_bottom:g}"
    if tag:
        print(f"Non-default run: outputs tagged '{tag}' (the plain-named baseline files are left untouched).")
    made = [fig_pressure(base, a.outdir, tag=tag), fig_zero_frequency(base, a.outdir, tag=tag),
            save_table(base, a.datadir, tag=tag)]
    print("Written:"); [print("  ", p) for p in made]

if __name__ == "__main__":
    main()