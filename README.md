# Scripts used in "X-ray micro-computed tomography imaging and resistivity measurements of a basalt sample during core flooding"

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23920256.svg)](https://doi.org/10.5281/zenodo.23920256)

Processing tools and manuscript notebooks for the Basalt core-flooding CT, pump, resistance, permeability, and timeline workflows. The notebooks reproduce the figures and tables of the Basalt data paper from the deposited HDF5 data; the command-line scripts cover the underlying conversion, registration, and pump/resistance processing.

## Install and run

Use the project environment through `uv`:

```powershell
uv sync --extra dev
uv run basalt-process-pump --help
```

To work with the notebooks, install the locked environment and start Jupyter in notebooks/:

```powershell
uv sync --frozen
cd notebooks
uv run jupyter lab
```

Always start Jupyter in notebooks/ (or run `jupyter nbconvert` from there). Each notebook finds `package_paths.py` by walking up from its working directory, which fails when Jupyter is started at the repository root. Open `START_HERE.ipynb` first.

## Data availability

The data these scripts and notebooks process (the deposited BagIt packages with the CT, pump, resistance, permeability and fluid-state records) are available from CO2DataShare:
[Skoll High vesicular basalt core-flooding data](https://co2datashare.org/dataset/skoll-high-vesicular-basalt-core-flooding-data).
Download the packages and point `data_base` at the directory that contains `BagIt` (see [Configuration](#configuration)).

## Configuration

All notebooks read their locations from `basalt.config.toml` in `notebooks/`. The file is git-ignored because it holds site-specific paths; the tracked [`notebooks/basalt.config.template.toml`](notebooks/basalt.config.template.toml) is its template. `START_HERE.ipynb` copies the template for you if the file is missing.

1. Copy `basalt.config.template.toml` to `basalt.config.toml` (in `notebooks/`).
2. Set `data_base` to the directory that contains `BagIt`. There is no built-in default; a notebook that needs data stops with an error naming `basalt.config.toml` when it is unset.
3. Optionally set `output_root` (generated files; default `notebooks/outputs/`), `pretest_processed_zip` or `pretest_processed_dir` (if the pre-test data are stored elsewhere), and `pretest_existing_run`, `cohort_existing_run` or `cohort_run` (to reuse completed runs).
4. Restart the kernel after editing.

Every entry maps to a `BASALT_<NAME>` environment variable (for example `BASALT_DATA_BASE`), and a variable already set in the environment overrides the file. Source volumes are read only. Registration can need hundreds of gigabytes of output space.

## Notebooks

`START_HERE.ipynb` and the numbered notebooks `00` to `13` share one Python environment and one output root. The numbers give the order; the *Inputs* column says what each notebook needs, so you can run only those you have the data for. Notebook 00 comes first for Figures 4 and 6 and Supplementary Figure 1, and notebook 05 comes first for Figures 7 and 8.

| Notebook | Analysis (manuscript figure) | Inputs | Saved result |
|---|---|---|---|
| `START_HERE.ipynb` | Checks the configuration and lists the notebooks | none | none |
| `00_pretest_segmentation.ipynb` | Pre-test HDF5 segmentation and 3D sensitivity | pre-test processed HDF5 ZIP | pre-test HDF5 masks, labels, tables |
| `01_figure2_beam_hardening.ipynb` | CT sections and radial profiles (Figure 2) | pre-test processed HDF5 ZIP | figure |
| `02_figure4_segmentation.ipynb` | Porespace segmentation (Figure 4) | 00 | figure |
| `03_figure6_segmentation_stages.ipynb` | Segmentation stages (Figure 6) | 00 | figure |
| `04_figure9_gaussian_detail.ipynb` | Gaussian detail (Supplementary Figure 1) | 00 | ROI cache and figure |
| `05_register_four_scans.ipynb` | Four-scan CT registration | four processed scan HDF5 files | registered cohort, transforms, validation |
| `06_fluid_comparison.ipynb` | Fluid comparison (Figure 8) | 05 | figure and settings |
| `07_figure7_registration.ipynb` | Registration validation (Figure 7) | 05 and 06 | figure and statistics |
| `08_figure5_ring_comparison.ipynb` | Ring examples (Figure 5) | pre-test and three scan HDF5 files | figure |
| `09_ct_inventory.ipynb` | CT conversion and scan inventory | processed CT HDF5 files | inventory and inspection |
| `10_ct_cylinder_crop.ipynb` | Cylinder crop examples | pre-test processed HDF5 files | automatic and reviewed crop HDF5 |
| `11_ct_porespace_analysis.ipynb` | Porespace analysis and the manuscript's 14.9% estimate | pre-test porespace HDF5, 10 and the pre-test processed data | plots and pore fractions |
| `12_pump_resistance_permeability.ipynb` | Pump, resistance, permeability | pump and resistance exports | tables and timeline handoffs |
| `13_timeline_tables.ipynb` | Timeline and key tables | 12, fluid-state and CT records | timeline and tables |

The numbered notebooks are committed with their saved outputs. Generated HDF5, transforms and intermediate tables go to the output root; the figure renderers save PNG/PDF files in their named figure folders next to the notebooks.

### Earlier reference notebooks

The first version of this repository shipped eight reference notebooks. They are replaced by the numbered notebooks above:

| Earlier reference notebook | Now |
|---|---|
| `01_ct_conversion_and_scan_inventory` | `09_ct_inventory` |
| `02_ct_cylinder_crop_examples` | `10_ct_cylinder_crop` |
| `03_ct_porosity_analysis_and_visualisation` | `11_ct_porespace_analysis` |
| `04_ct_global_registration` | `05_register_four_scans` |
| `05_ct_combined_volume_and_difference_visualisation` | `06_fluid_comparison` |
| `06_pump_resistance_permeability_processing` | `12_pump_resistance_permeability` |
| `07_timeline_and_key_tables` | `13_timeline_tables` |

The earlier raw-projection beam-hardening notebook is not part of this release; `01_figure2_beam_hardening` is a different analysis (Figure 2).

## Command-line scripts

| Command | Purpose | Notebook counterpart |
|---|---|---|
| `basalt-convert-amira` | Convert an Amira/Avizo `.am` volume to HDF5. | 09 |
| `basalt-convert-hdf5-to-amira` | Export an HDF5 volume as an Amira `.am` file. | 09 |
| `basalt-register-global` | Register CT volumes on a shared global grid. | 05 |
| `basalt-process-pump` | Clean and merge MODLab/Autolab pump exports. | 12 |
| `basalt-process-resistance` | Clean and merge resistance exports. | 12 |
| `basalt-process-permeability` | Add pump-derived flow-rate columns for permeability review. | 12 |
| `basalt-plot-timelines` | Create a simple pump/resistance timeline plot. | 13 provides the publication-focused timeline and key table. |

Example invocations:

```powershell
uv run basalt-convert-amira input.am output.hdf5 --dset data --gzip 4
uv run basalt-convert-hdf5-to-amira output.hdf5 output.am --dataset data_masked
uv run basalt-register-global --inputs scan1.hdf5 scan2.hdf5 --outputs scan1._global.hdf5 scan2._global.hdf5
uv run basalt-process-pump pump-1.txt pump-2.txt --output output/pump
uv run basalt-process-resistance resistance --pattern "*Hz_avg_combined.csv" --output output/resistance
uv run basalt-process-permeability output/pump.csv --volume-columns "GDS Perm Volume A_Eng" --output output/permeability.csv
uv run basalt-plot-timelines --pump output/pump.csv --resistance output/resistance.csv --output output/timeline.png
```

## Library-only helpers

`hdf5_inspection`, `ct_inventory`, `visual_checks`, and `zscore_functions` support the notebooks but do not currently expose command-line entry points.

## Scientific notes

- **Segmentation examples are sensitivity checks.** The Gaussian, multi-Otsu, ring-filter and cleanup examples assess data quality; they do not alter the deposited HDF5. Connected-region counts are 26-connected non-matrix labels, not individual pore bodies or hydraulic connectivity.
- **Three porosity-like numbers are not interchangeable.** The manuscript's 14.9% (notebook 11) is the fraction of voxels below 21,000 CT units inside a fixed radius-300 cylinder in the unfiltered pre-test greyscale. The 13.77% non-matrix fraction of notebook 00 uses the fitted specimen mask, a binary-smoothed matrix and a size cleanup. The 13.35% porespace-label fraction comes from the cylinder crop of notebook 10. None is a calibrated total porosity, and none should be substituted for another.
- **Registration varies slightly between runs.** The registration notebook estimates a rigid and then an affine SimpleITK transform from the original intensity volumes and applies them to the original HDF5 greyscale data. A fresh run can differ marginally from the saved outputs, so figures that depend on it (Figures 7 and 8) may differ in intensity by small amounts rather than match bit for bit.

## Citation and related publications

This repository forms part of the following publication, which is being submitted to *Scientific Data*:

> Betlem, P., Griffiths, L., Soldal, M., Park, J., Faleide, T. & Skurtveit, E.
> “X-ray micro-computed tomography imaging and resistivity measurements of a
> basalt sample during core flooding.” Manuscript submitted to *Scientific Data*.

It is also a companion to the following, already published, article:

> Betlem, P., Rosenqvist, M. P., Millett, J. *et al.* “Fluid flow behaviour in
> vesicular basalt samples from the Skoll High, Vøring Margin.” *Geomechanics
> and Geophysics for Geo-Energy and Geo-Resources* **12**, 7 (2026).
> [https://doi.org/10.1007/s40948-025-01080-9](https://doi.org/10.1007/s40948-025-01080-9)

If you use these scripts, please cite the archived software release
([DOI: 10.5281/zenodo.23920256](https://doi.org/10.5281/zenodo.23920256)) using the
metadata in [`CITATION.cff`](CITATION.cff), and, where relevant, the publications above.

## License

This repository is licensed under the [European Union Public Licence 1.2](LICENSE).
It includes adapted Amira-reading components whose original EUPL-1.2 and
Apache-2.0 terms and attributions are documented in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
