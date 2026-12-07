# Seismo Analytic

Open tools for seismic site characterisation: horizontal-to-vertical spectral ratios from earthquakes (EHVSR)
and ambient noise (MHVSR), with lognormal statistics, Cox et al. (2020) window rejection and the SESAME (2004)
criteria. A Python package (`seismoanalytic/`) holds the science; `app.py` is a Streamlit web interface on top.

The web app has five tabs: Data (waveforms, Fourier spectra with five smoothing methods, acceleration /
velocity / displacement with PGA, PGV, PGD and GMRotD50/I50), Ground motion (response spectra, GMRotD50/I50
spectra, Arias / Husid plot, durations, CAV, spectrum intensities), Fourier spectra, HVSR (MHVSR and EHVSR,
SESAME, Cox et al. 2020 rejection, RotD50 / single-azimuth horizontals, azimuthal HVSR as heat map or 3D surface,
spatial HVSR over several stations with Voronoi area weights), Diffuse field (diffuse-field H/V after
Sánchez-Sesma et al. 2011; inversion for the Vs profile and a Vs30 range with the Kawase et al. 2011
forward model and the search limits of Pornsopin et al. 2024) and About and methods.

## Install and run

The app is plain Python (3.10 or newer), and all its packages (NumPy, SciPy, pandas, ObsPy, Streamlit, Plotly)
work on Windows, macOS and Linux.

### Windows (Command Prompt or PowerShell)

```bat
git clone https://github.com/payam-asa/seismo-analytic.git
cd seismo-analytic
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[all]"
python -m pytest -q
seismoanalytic app
```

### macOS and Linux (Terminal)

```bash
git clone https://github.com/payam-asa/seismo-analytic.git
cd seismo-analytic
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
python -m pytest -q
seismoanalytic app
```

`pip install -e ".[all]"` installs the package with the web app, plotting and tests, and the `seismoanalytic`
command (`streamlit run app.py` still works too). The tests cover HVSR, ground motion, inversion, the command line
and an app smoke test; the app opens at http://localhost:8501. Without the web app: `pip install -e .` (library and
command line only).
(Don't add `# comments` after these commands: zsh, the macOS default shell, passes them on as arguments.)

In the app: upload the E, N and Z files of one or more recordings, or use the synthetic demo. Readable formats:
MiniSEED, SAC, GCF (Güralp), GSE2, K-NET, SEISAN, Kinemetrics EVT and the other formats ObsPy reads; SESAME ASCII
(SAF, e.g. from Geopsy or Tromino); PEER strong-motion files (.AT2, three files per record, converted from g to m/s²
and rotated to north/east from any pair of perpendicular azimuths); IRIS TSPAIR; plain text with E N Z columns.
Counts-based files use the calibration factor in the sidebar; PEER and SAF files with physical units do not.
Several recordings can be uploaded at once; files are grouped into 3-component records by station, instrument and
start time.

## Validation

Seismo Analytic is checked against hvsrpy 2.1 on synthetic records and on open, real ambient-noise data
(CentrePort, Wellington; Cox & Vantassel 2018). With the same settings the two codes keep the same windows,
give the same f0 and agree to a few hundredths of a per cent on the mean H/V curve. Details, figures and how to
reproduce them: [`validation/README.md`](validation/README.md).

The Vs30 inversion is checked against measured (PS-logging) Vs30 at KiK-net stations in Japan: tuned on 12
stations, then tested once on 20 new stations under a protocol fixed before the test data were downloaded. With
surface H/V only, the median ratio inverted / measured Vs30 was 0.93 and the measured value fell inside the
reported 68 % range at 17 of 20 stations (90 % range: 19 of 20). The joint surface + borehole method was biased low
on the new stations (median 0.75; 9 of 18 inside the 68 % range). Soft sites (Vs30 < 250 m/s) can be overestimated
from surface H/V alone. Details: [`validation/README.md`](validation/README.md).

```bash
pip install hvsrpy ipython matplotlib
python scripts/validate_hvsrpy.py
python scripts/validate_centreport.py
python scripts/validate_kiknet.py --synthetic 4 --sensor joint     # self-test of the KiK-net validation
```

## Developer scripts (need data that is not included)

`scripts/validate_station.py` and `scripts/eval_picks.py` compare the package with the author's research
notebooks on station data that cannot be redistributed. They are kept for reproducibility of the development and
do not run without that data (folder set by the environment variable `PYM_SEIS_DIR`).

## Command line

The same analysis without the browser, for many files at once: one result per station (all its records pooled) or
per record (`--group record`).

```bash
seismoanalytic info DATA_FOLDER
seismoanalytic hvsr --batch DATA_FOLDER --out results --plot
seismoanalytic hvsr --batch DATA_FOLDER --settings seismoanalytic_settings.json
seismoanalytic hvsr --batch KIKNET_FOLDER --mode earthquake --noise-min 5 --p-pad 1
seismoanalytic hvsr --help
```

`hvsr` writes `summary.csv` (f0, A0, per-window f0 statistics, SESAME checks of every station), per station
`<name>_hvsr.csv` (mean curve, ±1σ, σ), `<name>.hv` (Geopsy layout) and with `--plot` a PNG, and
`settings_used.json`. `--settings` takes the settings file saved in the app (sidebar → Settings file), so batch
results match the app; options given on the command line override it. Earthquake mode takes P and S from the file
header when it has the event (K-NET, KiK-net: hypocentre + iasp91), otherwise picks them automatically. Triggered
strong-motion records start only ~15 s before the trigger, hence `--noise-min 5 --p-pad 1`.

## Package layout

| Module | Contents | From |
| --- | --- | --- |
| `io.py` | MiniSEED/SAC (ObsPy), TSPAIR, text readers; grouping into 3-component records | Combined §2 |
| `processing.py` | Calibration, detrend, zero-phase bandpass, Hampel despike, instrument-aware band | Combined §3 |
| `spectra.py` | Konno–Ohmachi weights from FFT bins to a log grid; smoothed spectra | z05 §1 |
| `hvsr.py` | `HVSRConfig`; MHVSR windows with STA/LTA (SESAME, as Geopsy) or 1-s RMS anti-trigger; EHVSR S / S + coda with SNR mask; lognormal stats; Cox et al. rejection; peaks; SESAME; RotD50 / azimuth horizontals; azimuthal HVSR; diffuse-field H/V | z05 §0, §1, §3; new |
| `spatial.py` | Voronoi area weights of stations inside the (buffered) convex hull; area-weighted lognormal f0 statistics, deterministic or statistical (after Cheng et al. 2021) | new |
| `inversion.py` | Kawase et al. (2011) earthquake H/V forward model (Thomson–Haskell S and P transfer functions, sensor depth), Table 1 limits of Pornsopin et al. (2024), random + neighbourhood search, Vs30 percentiles and NEHRP classes | z03 |
| `picking.py` | Automatic P (STA/LTA + AIC on Z) and S (AIC on the horizontals) picks; theoretical first P and S from a catalogue event (USGS) with iasp91 | new |
| `synthetic.py` | Noise with a known resonance, for tests and the demo | new |
| `kiknet.py` | PS-logging profiles, Vs30 of a profile, search limits for KiK-net sites, synthetic NIED files | new |
| `settings.py` | Save/load the app settings (JSON); translate them into command-line options | new |
| `cli.py` | The `seismoanalytic` command: `app`, `info`, `hvsr` | new |
| `webapp/app.py` | The Streamlit app (the root `app.py` only starts it) | new |

## References

- Albarello, D. & Lunedei, E. (2013). Combining horizontal ambient vibration components for H/V spectral ratio
  estimates. GJI 194, 936–951. https://doi.org/10.1093/gji/ggt130
- Cheng, T., Hallal, M. M., Vantassel, J. P. & Cox, B. R. (2021). Estimating unbiased statistics for fundamental
  site frequency using spatially distributed HVSR measurements and Voronoi tessellation. J. Geotech.
  Geoenviron. Eng. 147(8), 04021068. https://doi.org/10.1061/(ASCE)GT.1943-5606.0002551
- Cox, B. R., Cheng, T., Vantassel, J. P. & Manuel, L. (2020). A statistical representation and frequency-domain
  window-rejection algorithm for single-station HVSR measurements. GJI 221(3), 2170–2183.
  https://doi.org/10.1093/gji/ggaa119
- Kawase, H., Sánchez-Sesma, F. J. & Matsushima, S. (2011). The optimal use of horizontal-to-vertical spectral
  ratios of earthquake motions for velocity inversions based on diffuse-field theory for plane waves. BSSA
  101(5), 2001–2014. https://doi.org/10.1785/0120100263
- Konno, K. & Ohmachi, T. (1998). Ground-motion characteristics estimated from spectral ratio between horizontal
  and vertical components of microtremor. BSSA 88(1), 228–241. https://doi.org/10.1785/BSSA0880010228
- Pornsopin, P., Chaila, S., Promsuk, C., Kamjudpai, C., Pananont, P., Phetkongsakul, K., Rungjaeng, W. &
  Boonchu, N. (2024). Seismic hazard microzonation map for the central plain of Thailand. Progress in Applied
  Science and Technology 14(1), 42–53. https://doi.org/10.60101/past.2024.251551
- Sánchez-Sesma, F. J., Rodríguez, M., Iturrarán-Viveros, U., Luzón, F., Campillo, M., Margerin, L.,
  García-Jerez, A., Suarez, M., Santoyo, M. A. & Rodríguez-Castellanos, A. (2011). A theory for microtremor H/V
  spectral ratio: application for a layered medium. GJI 186(1), 221–225.
  https://doi.org/10.1111/j.1365-246X.2011.05064.x
- SESAME (2004). Guidelines for the implementation of the H/V spectral ratio technique on ambient vibrations.

## Contributing and support

Questions, bug reports and suggestions: open an issue on GitHub. How to contribute code: see
[`CONTRIBUTING.md`](CONTRIBUTING.md). Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## How to cite

See `CITATION.cff` (GitHub shows a "Cite this repository" button). A DOI will be added with the first archived release.

## Licence

MIT, see `LICENSE`. Seismic data used during development are not included and are not redistributed.
