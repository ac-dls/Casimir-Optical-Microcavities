# Casimir Cavity Digital Twin

A first-principles simulation of a **self-assembled Casimir microcavity**: a gold flake floating above a gold film in salt water, where the size of the water gap is set by a balance of Casimir–Lifshitz attraction and electrostatic double-layer repulsion. A molecular photoswitch (spiropyran/merocyanine) is then placed inside the gap to study how the cavity affects a photochemical reaction and how gap drift biases an optical measurement of it.

The model system follows the experiments of Munkhbat et al., *Nature* 597, 214 (2021) and Hošková et al., *PNAS* 122, e2505144122 (2025). All code runs on a laptop CPU with free, open-source Python.

![Summary figure](Casimir%20Images/16_summary_figure.png)

## Pipeline

Each step is a standalone script that reads the output of the previous one, prints numerical checks, and saves figures to `Casimir Images/` and tables to `Casimir Data/`.

| Step | Script | Physics | Output |
|---|---|---|---|
| 1 | `Electrostatics_CS1.py` | Dielectric response ε(iξ) of water and gold at Matsubara frequencies (Drude + interband model; Kramers–Kronig transform of tabulated data) | Figures 01–03 |
| 2 | `Lifshitz_CS2.py` | Finite-temperature Lifshitz free energy and pressure for thin gold films across water, with ion-screened zero-frequency term | Figures 04–05, `lifshitz_baseline.csv` |
| 3 | `DoubleLayer_CS3.py` | Nonlinear Poisson–Boltzmann double-layer repulsion, equilibrium gap, thermal fluctuations and barrier vs salt; three surface-charge laws; inverse problem | Figures 06–08, `equilibrium_vs_salt.csv` |
| 4 | `Optics_CS4.py` | Transfer-matrix optics of the cavity with a Lorentz-oscillator photoswitch; resonant gap; weak vs strong coupling | Figures 09–12, `optics_resonant_cavity.csv` |
| 5 | `Kinetics_CS5.py` | Photoswitching kinetics in the cavity; absorption enhancement; evaporation-driven gap drift; single-wavelength vs gap-aware readout | Figures 13–15, `kinetics_summary.csv` |
| 6 | `Summary_CS6.py` | Four-panel summary figure from the tables above | Figure 16 |

## Key results

- **Equilibrium gap.** Using the surface-charge law measured by Hošková et al., with no fitted parameters, the model reproduces their measured gaps within 2–9 nm over 0.165–0.75 mM KBr.
- **Optics validation.** The transfer-matrix model reproduces the cavity resonances reported by Munkhbat et al. within 1–3%.
- **Cavity on the dye band.** The cavity mode sits on the merocyanine band (512 nm) at a gap of about 106 nm, reached at about 0.55 mM KBr. At realistic concentrations the system is in weak coupling, and the cavity raises the light absorbed by the dye about 1.3 times.
- **Gap drift biases kinetics.** At a single probe wavelength, a 1 nm change in gap mimics a change of about 0.45 in the merocyanine fraction. Slow evaporation (0.1–1% volume per minute) makes a single-wavelength readout report 0.41–0.87 of the true rate; fitting the gap and the chemistry together from 12 wavelengths recovers it within 3%.

## Quick start

**Requirements:** Python 3.9 or later with NumPy, SciPy and Matplotlib.

```bash
conda create -n casimir python=3.11 numpy scipy matplotlib
conda activate casimir
```

**Input data** (place in the repository folder):

- `Olmon-sc.csv`: optical constants of single-crystal gold (Olmon et al. 2012), downloaded from [refractiveindex.info](https://refractiveindex.info) (Au, Olmon et al. 2012: single-crystal). `Olmon-ev.csv` (evaporated gold) is used for the bottom film if present.
- `hoskova_measured.csv`: equilibrium gaps read from Fig. 4C of Hošková et al. (2025), columns `kbr_mM;Leq_nm;sd_nm`. Comma or semicolon separators are both accepted.

**Run the steps in order:**

```bash
python Electrostatics_CS1.py
python Lifshitz_CS2.py
python DoubleLayer_CS3.py --measured hoskova_measured.csv
python Optics_CS4.py
python Kinetics_CS5.py --law hoskova_fit
python Summary_CS6.py --law hoskova_fit
```

Every script prints its checks to the terminal; `python <script> --help` lists its options. Runs with non-default settings write tagged file names, so the baseline outputs are never overwritten.

## Repository structure

```
├── Electrostatics_CS1.py      # step 1: ε(iξ) of water and gold
├── Lifshitz_CS2.py            # step 2: Casimir–Lifshitz free energy and pressure
├── DoubleLayer_CS3.py         # step 3: double layer, equilibrium gap vs salt
├── Optics_CS4.py              # step 4: cavity optics and photoswitch coupling
├── Kinetics_CS5.py            # step 5: photoswitching kinetics and drift bias
├── Summary_CS6.py             # step 6: summary figure
├── Olmon-sc.csv               # gold optical constants (input)
├── hoskova_measured.csv       # measured gaps (input)
├── Casimir Images/            # figures 01–16
└── Casimir Data/              # tables passed between steps
```

## Validation

Each script checks itself against known limits or published data, including:

- convergence of Matsubara sums and quadrature;
- the ideal-metal Casimir limit;
- linear vs nonlinear vs exact Poisson–Boltzmann double-layer forms;
- energy conservation in the transfer-matrix model (to 10⁻¹⁵);
- Beer–Lambert absorption for the layer without mirrors;
- agreement of the force crossings in Step 6 with the equilibrium table of Step 3;
- comparison with the measured gaps of Hošková et al. and the resonances of Munkhbat et al.

## Limitations

- Plates are planar, parallel and laterally infinite; flake edges, tilt, rotation and roughness are not modelled.
- Both gold films use one optical table; results depend noticeably on the gold optical constants.
- The weak-overlap Poisson–Boltzmann form neglects CTAB layers, charge regulation and ion correlations, so barrier heights are semi-quantitative.
- The merocyanine absorption band (512 nm, 4.5 × 10⁴ M⁻¹cm⁻¹, 0.35 eV) is assumed; quantum yields are taken as unchanged in the cavity, which holds only in weak coupling.
- The gap decorrelation time (~1 s) and the evaporation rates are estimates; optics are computed at normal incidence only.

## References

1. B. Munkhbat et al., Tunable self-assembled Casimir microcavities and polaritons, *Nature* **597**, 214 (2021). [doi:10.1038/s41586-021-03826-3](https://doi.org/10.1038/s41586-021-03826-3)
2. M. Hošková et al., Casimir self-assembly: A platform for measuring nanoscale surface interactions in liquids, *PNAS* **122**, e2505144122 (2025). [doi:10.1073/pnas.2505144122](https://doi.org/10.1073/pnas.2505144122)
3. B. Küçüköz et al., Quantum trapping and rotational self-alignment in triangular Casimir microcavities, *Sci. Adv.* **10**, eadn1825 (2024). [doi:10.1126/sciadv.adn1825](https://doi.org/10.1126/sciadv.adn1825)
4. R. L. Olmon et al., Optical dielectric function of gold, *Phys. Rev. B* **86**, 235147 (2012). [doi:10.1103/PhysRevB.86.235147](https://doi.org/10.1103/PhysRevB.86.235147)
5. J. Fiedler et al., Full-spectrum high-resolution modeling of the dielectric function of water, *J. Phys. Chem. B* **124**, 3103 (2020). [doi:10.1021/acs.jpcb.0c00410](https://doi.org/10.1021/acs.jpcb.0c00410)
6. R. S. Decca et al., Novel constraints on light elementary particles and extra-dimensional physics from the Casimir effect, *Eur. Phys. J. C* **51**, 963 (2007). [doi:10.1140/epjc/s10052-007-0346-z](https://doi.org/10.1140/epjc/s10052-007-0346-z)
7. M. Hammarson et al., Characterization of the thermal and photoinduced reactions of photochromic spiropyrans in aqueous solution, *J. Phys. Chem. B* **117**, 13561 (2013). [doi:10.1021/jp408781p](https://doi.org/10.1021/jp408781p)
8. A. H. Harvey, J. S. Gallagher, J. M. H. Levelt Sengers, Revised formulation for the refractive index of water and steam, *J. Phys. Chem. Ref. Data* **27**, 761 (1998). [doi:10.1063/1.556029](https://doi.org/10.1063/1.556029)
9. I. H. Malitson, Interspecimen comparison of the refractive index of fused silica, *J. Opt. Soc. Am.* **55**, 1205 (1965). [doi:10.1364/JOSA.55.001205](https://doi.org/10.1364/JOSA.55.001205)

The full list, with the reasoning behind each step, is in the accompanying activities report.

## Author

Ana — M.Sc. in Nanotechnology Engineering, COPPE/UFRJ (Brazil).
