# EAGLE Tools

Tools for processing and evaluating Anemoi-based EAGLE ML models.

## ⚠️  Disclaimer ⚠️

This package is pip-installable, but it is research code rather than
well-documented and tested software.
There are likely better and more efficient ways to accomplish the main
functionality of this package, but this gets the job done.

## Installation

For more discussion on installing the right versions of torch and
flash-attention, see
[this discussion](https://github.com/NOAA-PSL/eagle-tools/discussions/29).

### Optional dependency groups (extras)

To keep the default install lightweight, most functionality lives behind
optional dependency groups ("extras"). A bare `pip install eagle-tools` only
installs the minimal core needed to run the CLI and lightweight commands.
Opt into additional features with bracketed extras:

| Extra | Enables | Install |
| --- | --- | --- |
| `eagle-pipeline` | `inference`, `prewxvx`, `postwxvx` | `pip install 'eagle-tools[eagle-pipeline]'` |
| `plotting` | `figures`, `movies` (xmovie separate), `performance-heatmap`, `performance-violin` | `pip install 'eagle-tools[plotting]'` |
| `evaluation` | `metrics`, `spatial`, `spectra`, `obs-metrics` | `pip install 'eagle-tools[evaluation]'` |
| `aml` | `amlsync` (sync MLflow logs to Azure ML) | `pip install 'eagle-tools[aml]'` |
| `all` | all package-defined runtime extras (not xmovie or conda/system deps) | `pip install 'eagle-tools[all]'` |
| `dev` | pip-installable test/development dependencies (excluding xmovie) | `pip install -e '.[dev]'` |

You can combine groups, e.g. `pip install 'eagle-tools[plotting,evaluation]'`.

Movies require the `plotting` extra and the separately installed `xmovie`
package:

```bash
pip install 'eagle-tools[plotting]'
pip install git+https://github.com/timothyas/xmovie.git@feature/gif-scale
```

The `all` extra includes all package-defined runtime extras, but it does not
include xmovie or conda/system dependencies.

The following dependencies are **not** pulled in by any extra:
- `xesmf` — conda-only and required by the `postprocess` command.
- An MPI implementation plus `mpi4py` — required for MPI-parallelized
  `metrics` / `spectra` runs.

### Install as a user

The package requires Python >= 3.10.
Since some dependencies are only available on conda, it's recommended to create
a conda environment for all dependencies.
Note that this package is not (yet) available on conda, but it can still be
installed via pip.

Note also that the module load statements are for working on Perlmutter, and
would need to be changed for different machines.

```bash
module load cudnn nccl
conda create -n eagle -c conda-forge python=3.12 ufs2arco
conda activate eagle
pip install git+https://github.com/timothyas/xmovie.git@feature/gif-scale
pip install anemoi-datasets anemoi-graphs anemoi-models anemoi-training[azure] anemoi-inference anemoi-utils anemoi-transform
pip install eagle-tools
pip install "torch<2.7" torchvision
pip install --no-cache-dir --no-build-isolation flash-attn==2.7.4.post1
pip install "mlflow-skinny<3.0"
```

Note that it is no longer necessary to `module load gcc` since `gcc-native` is a
loaded default.
Also, it is possible to install ufs2arco without mpich as detailed
[here](https://ufs2arco.readthedocs.io/en/latest/installation.html#install-from-conda-forge-without-mpi),
since this may be necessary to hook up to prebuilt MPI distributions on different HPC machines.

### Install as a developer (Perlmutter example)

It is sometimes necessary to install Anemoi, ufs2arco, and EAGLE Tools repos so
that they are modifiable.
This requires a slightly different path than the one outlined above.
The following steps worked on Perlmutter on Dec 9, 2025.
Unfortunately, some packages (e.g., flash-attn, torch) throw different errors
based on how the machine is configured, so your mileage may vary.

Note that here we set the environment `repo_path`, which assumes that all
repositories are located in that location.
This will need to be changed as necessary based on your repo locations.
Also, developers may not need to install editable versions of every single repo
as is done here, it's up to you.

```bash
module load cudnn nccl
export repo_path=$HOME
conda create -n eagle -c conda-forge python=3.12 xesmf esmf=*=nompi* jupyter seaborn
conda activate eagle
MPICC="cc -shared" pip install --force --no-cache-dir --no-binary=mpi4py mpi4py
pip install git+https://github.com/timothyas/xmovie.git@feature/gif-scale
pip install -e $repo_path/anemoi-utils
pip install -e $repo_path/anemoi-transform
pip install -e $repo_path/anemoi-datasets
pip install -e $repo_path/anemoi-core/graphs
pip install -e $repo_path/anemoi-core/models
pip install -e $repo_path/anemoi-core/training[azure]
pip install -e $repo_path/anemoi-core/inference
pip install -e $repo_path/ufs2arco
pip install -e $repo_path/eagle-tools
pip install "torch<2.7" torchvision
pip install --no-cache-dir --no-build-isolation flash-attn==2.7.4.post1
pip install "mlflow-skinny<3.0"
```

### Running the tests

The unit tests run on small synthetic datasets, so they need no external data.
From the repo root, in the `eagle` environment:

```bash
pip install -e ".[dev]"
coverage run -m pytest -m unit
coverage report
```

The `xesmf` dependency is conda-only and should come from
`.github/environment.yaml` (or an equivalent conda environment); the `dev` extra
installs pip-installable test dependencies except xmovie. Movie-only tests skip
when xmovie is unavailable.

CI runs the same commands in the environment defined in
`.github/environment.yaml`.

## Usage

Every command except `amlsync` takes a single YAML config file:

```bash
eagle-tools COMMAND config.yaml
```

To use an example, copy its YAML block from the
[Example configurations](#example-configurations) appendix into a local file
such as `config.yaml`, then pass that path to the CLI. Full documentation of
each config option is available with `eagle-tools COMMAND --help`.

| Command | Description | Extra | Example config |
| --- | --- | --- | --- |
| `inference` | Run Anemoi inference over many initial conditions | `eagle-pipeline` | [Inference configuration](#inference-configuration) |
| `postprocess` | Split/regrid nested output into LAM and global files | `all` + `xesmf` | [Postprocess configuration](#postprocess-configuration) |
| `metrics` | Area-weighted RMSE and MAE versus a target dataset | `evaluation` | [Metrics configuration](#metrics-configuration) |
| `spatial` | Spatial maps of RMSE and MAE | `evaluation` | [Spatial configuration](#spatial-configuration) |
| `spatial-forecast` | Spatial RMSE/MAE between two forecasts | `evaluation` | [Spatial forecast configuration](#spatial-forecast-configuration) |
| `spectra` | Power spectra | `evaluation` | [Spectra configuration](#spectra-configuration) |
| `figures` | Target versus prediction maps at one time | `plotting` | [Figures configuration](#figures-configuration) |
| `movies` | Target versus prediction animations | `plotting` + xmovie | [Movies configuration](#movies-configuration) |
| `obs-metrics` | Verify forecasts against observations | `evaluation` | [Observation metrics configuration](#observation-metrics-configuration) |
| `prewxvx` | Prepare forecasts for wxvx | `eagle-pipeline` | [Prewxvx configuration](#prewxvx-configuration) |
| `postwxvx` | Gather wxvx statistics | `eagle-pipeline` | [Postwxvx configuration](#postwxvx-configuration) |
| `performance-heatmap` | Regional improvement heatmaps | `plotting` | [Performance heatmap configuration](#performance-heatmap-configuration) |
| `performance-violin` | All-response violin plots | `plotting` | [Performance violin configuration](#performance-violin-configuration) |
| `amlsync` | Sync offline MLflow logs to Azure ML | `aml` | (command-line options) |

### Conventions shared by most commands

- **Dates:** `start_date`, `end_date` and `freq` define the initial conditions
  (t0) via `pandas.date_range`. `lead_time` is the forecast length in hours.
- **Forecast files:** with `from_anemoi: true` (default), forecasts are read
  from `{forecast_path}/{t0:%Y-%m-%dT%H}.{lead_time}h.nc`, which is the layout
  `inference` writes. With `from_anemoi: false`, `forecast_path` is a
  ufs2arco-style forecast Zarr store.
- **`model_type`:** one of `global`, `lam`, `nested-lam` (LAM part of a nested
  model) or `nested-global` (nested model regridded to a regular global grid).
  Nested models need `lam_index` (number of LAM grid points). Lambert
  Conformal LAM grids need `lcc_info: {n_x: ..., n_y: ...}`. `nested-global`
  also needs `forecast_regrid_kwargs` and `anemoi_reference_dataset_kwargs`
  (see the [metrics configuration](#metrics-configuration)).
- **Subsetting:** `vars_of_interest` and `levels` limit the variables and
  pressure levels processed.
- **Edge trimming:** `trim_edge` / `trim_forecast_edge` take
  `[left, right, bottom, top]` grid-point counts for LAM grids.
- **Paths:** environment variables (e.g. `${SCRATCH}`) are expanded in any
  config key containing `path`. `output_path` is created if needed.
- **MPI:** set `use_mpi: true` and launch with `srun`/`mpirun` to spread
  initial conditions across ranks. Per-rank logs go to `log_path`
  (default `eagle-logs/<command>`). Supported by `inference`, `metrics`,
  `spatial`, `spatial-forecast`, `spectra`, `obs-metrics` and `prewxvx`.

### Inference

Runs [Anemoi inference](https://anemoi.readthedocs.io/projects/inference/en/latest/)
once per initial condition, loading the model from `checkpoint_path` only once.
Initial conditions come from the Anemoi dataset described by
`input_dataset_kwargs`.

```bash
eagle-tools inference config.yaml
srun --ntasks=4 --gpus-per-task=1 eagle-tools inference config.yaml  # one GPU per rank
```

- Output: `{output_path}/{t0}.{lead_time}h[.member{NNN}][.lam].{nc|zarr|grib}`
- `output_format`: `netcdf` (default), `zarr`, `grib`, or `tee` with a
  `tee: [netcdf, grib]` list. Use `grib_template` to configure GRIB encoding.
- `vars_of_interest` / `vars_to_drop` (only one) use Anemoi names with a level
  suffix, e.g. `t_850`.
- `n_members` and `base_seed` support stochastic models. `extract_lam` saves
  only the LAM domain of a nested model. `overwrite_existing: false` skips
  dates that already have output.

### Postprocess

For nested model output: for each t0, writes a LAM-only file and a global file
(with the LAM bilinearly regridded to global resolution) to the current
working directory as `lam_{t0}.240h.nc` and `global_{t0}.240h.nc`. It
currently expects 240 h input files at
`{raw_inference_files_base_path}/{t0}.240h.nc`. Requires `xesmf` (conda).

```bash
eagle-tools postprocess config.yaml
```

### Averaged Error Metrics

Grid-cell-area-weighted RMSE and MAE against the Anemoi dataset at
`verification_dataset_path`, averaged over space and kept per t0 and lead time.

```bash
eagle-tools metrics config.yaml
```

- Output: `{output_path}/{rmse,mae}.{model_type}.nc`
- `subregions` adds regional files `{metric}.{model_type}.{region}.nc` plus a
  mask file `subregions.{model_type}.nc`.
- `n_members > 1` adds ensemble metrics such as spread and CRPS.
- `forecast_regrid_kwargs` / `target_regrid_kwargs` evaluate on a common grid.

### Spatial Error Metrics

Same inputs as `metrics`, but averages over initial conditions rather than
space, producing maps per lead time.

```bash
eagle-tools spatial config.yaml
```

- Output: `{output_path}/spatial.{rmse,mae}.{model_type}.nc`, or
  `spatial.{rmse,mae}.perIC.{model_type}.nc` with `keep_t0: true` (large).

### Spatial Error Between Two Forecasts

Spatial RMSE/MAE where `forecast1` is the reference and `forecast2` the
prediction. Each forecast block has its own `model_type`, `path`,
`from_anemoi`, `lam_index`, `trim_edge`, `lcc_info` and regrid options.

```bash
eagle-tools spatial-forecast config.yaml
```

- Output: `{output_path}/spatial.{rmse,mae}.{fc1_type}v{fc2_type}.fc1vfc2.nc`
- `decompose: {enabled: true, max_fhr: 48}` also writes a per-t0 difference
  Zarr and bias/variance/RMSE decomposition maps.

### Power Spectra

Power spectrum of the forecasts, averaged over initial conditions. No
verification dataset is needed.

```bash
eagle-tools spectra config.yaml
```

- Output: `{output_path}/spectra.{model_type}.nc`
- Options: `min_delta_lat` (default 0.0003), `fhr_select`, `member`.

### Verify Against Observations

Interpolates forecasts to conventional observations (radiosondes and surface
stations from NNJA via `nnja_ai.DataCatalog`), applies PREPBUFR QC filtering,
and computes RMSE, MAE, bias and count per lead time. Observation sources are
configured in `src/eagle/tools/config/obs_metrics.yaml`.

```bash
eagle-tools obs-metrics config.yaml
```

- Output: `{output_path}/{metric}.convobs.{model_type}[.{region}].nc`, which
  are the inputs to `performance-heatmap` / `performance-violin`.
- Options: `temporal_window` (default `30min`), `max_qc_value` (default 2),
  `subregions`, `n_members`. Derived `wind_speed` / `10m_wind_speed` need
  their u/v components in `vars_of_interest`.

### wxvx Verification

`prewxvx` converts forecasts into 2D gridded files with metadata for
[wxvx](https://github.com/maddenp-cu/wxvx). After running wxvx, `postwxvx`
gathers MET `_cnt.txt` statistics into one NetCDF per variable with
dimensions `(t0, fhr)`.

```bash
eagle-tools prewxvx config.yaml
# ... run wxvx ...
eagle-tools postwxvx config.yaml
```

- `prewxvx` output:
  `{output_path}/{model_type}.{t0}.{lead_time}h[.timestep_*][.variable_*].{ext}`.
  Options: `format` (`netcdf`/`zarr`/`grib`), `per_timestep`, `per_variable`,
  `chunks`, `attributes`, `rename_to_longnames`,
  `rename_curvilinear_coords_to_latlon`.
- `postwxvx` reads `{work_path}/run/stats/...` for each variable in
  `variable_prefixes` and lead times from the `leadtimes` start/end/step block,
  and writes `{work_path}/{variable}.nc`. MPI is not supported.

### Visualize Predictions Compared to Targets

Make figures or movies showing targets and predictions side by side. Targets
are opened with `anemoi.datasets.open_dataset(**verification_dataset_kwargs)`.
For figures, `end_date` is the time plotted from the forecast initialized at
`start_date`. For movies, every timestamp between `start_date` and `end_date`
is shown.

```bash
eagle-tools figures config.yaml
eagle-tools movies config.yaml
```

- Output: `{output_path}/{variable}[.level{level}].{t0}.{tf}.{jpeg|gif|mp4}`
- Temperatures are shown in °C. `wind_speed`, `10m_wind_speed`,
  `80m_wind_speed` and `100m_wind_speed` can be derived from their components.
- Styling defaults are in `src/eagle/tools/config/defaults.yaml`. Override
  them with `fig_kwargs` (dpi, size, projection, cartopy features),
  `per_variable_kwargs` (cmap, vmin, vmax), `units`, and an optional
  `contours` overlay.

### Compare Model Performance

Scorecard-style plots built from metric NetCDF files (e.g. `obs-metrics`
output): regional improvement heatmaps and all-response violin plots.

```bash
eagle-tools performance-heatmap config.yaml
eagle-tools performance-violin config.yaml
```

Fully annotated configs are also packaged in
`src/eagle/tools/config/performance_heatmap.yaml` and
`src/eagle/tools/config/performance_violin.yaml`. Both read one `input_path`
root and write to one `output_path`. Each model only needs a directory name
for the common layout. Standard model labels, colors, filename patterns,
regions, variables and levels have built-in defaults, and can be overridden
in YAML when needed.

Expected input layout:

```text
new_data/
  nested_eagle_global_2025/
    rmse.convobs.nested-global.nc
    rmse.convobs.nested-global.conus.nc
  gfs_2025/
    rmse.convobs.global.nc
    rmse.convobs.global.conus.nc
  aifs_2025/
  aigfs_2025/
  nested_eagle_lam_2025/
    rmse.convobs.nested-lam.nc
  hrrr_2025/
    rmse.convobs.lam.nc
```

Built-in model keys are `nested_eagle_global`, `nested_eagle_lam`, `gfs`,
`aifs`, `aigfs`, `ecmwf_ifs` and `hrrr`.

By default, models are compared only on the initialization times (`t0`) and
forecast hours (`fhr`) they all share (`require_exact_time_match: true`).
Optional `years`, `months`, or `start_date` / `end_date` filters are applied
before matching.

If directory names differ from the defaults, override only those:

```yaml
models:
  gfs:
    directory: my_gfs_scores
```

- Heatmap: each `plots` entry sets `candidate_model` and `baseline_model`.
- Violin: each `plots` entry sets `models`, `regions` and `lead_hours`. A
  summary CSV is written next to each PNG.

Output names include the plot type, regions, models, metric and lead range,
for example
`heatmap_regions-global-nh-sh-conus_models-nested_eagle_global-vs-gfs_rmse_d1-d10.png`.

### Sync MLflow Logs to Azure ML

Uploads an offline MLflow experiment to Azure Machine Learning. Takes no YAML
config. Requires `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `AZURE_CLIENT_ID`
and `AZURE_CLIENT_SECRET` in the environment.

```bash
eagle-tools amlsync \
    --offline_path /path/to/training/logs/mlflow \
    --local_id <18-character experiment ID> \
    --remote_name <AML experiment group>
```

## Example configurations

Copy an example into a local YAML file such as `config.yaml`, then pass
that path to the CLI. The examples are ordered to match the command table,
and each fenced block is an independent YAML document.

### Inference configuration

```yaml
# Runs Anemoi inference once per initial condition (t0) between start_date and
# end_date. One file is written per t0 (and per member if n_members > 1):
#   {output_path}/{t0:%Y-%m-%dT%H}.{lead_time}h[.member000][.lam].{nc|zarr|grib}
#
# Environment variables (e.g. ${SCRATCH}) are expanded in any key containing "path".

# --- Required ---
start_date: "2023-01-01T00"
end_date: "2023-01-31T18"
freq: 6h
lead_time: 240                      # hours
checkpoint_path: ${SCRATCH}/eagle/training/checkpoint/inference-last.ckpt
output_path: ${SCRATCH}/eagle/inference

# Passed straight to anemoi.datasets.open_dataset to get initial conditions.
# Global model example:
input_dataset_kwargs:
  dataset: ${SCRATCH}/eagle/data/gfs.zarr
  frequency: 6h
# Nested (global + LAM) model example:
# input_dataset_kwargs:
#   cutout:
#     - dataset: ${SCRATCH}/eagle/data/hrrr.zarr
#       trim_edge: [10, 11, 10, 11]
#     - dataset: ${SCRATCH}/eagle/data/gfs.zarr
#   adjust: all
#   min_distance_km: 0
#   frequency: 6h

# --- Optional ---
runner: default                     # anemoi-inference runner name
device: cuda                        # or "cpu"
# precision: "16-mixed"
extract_lam: false                  # nested models only: save only the LAM domain
overwrite_existing: false           # skip t0 whose output already exists

# Output format: netcdf (default), zarr, grib, or tee (several at once)
output_format: netcdf
# output_format: tee
# tee: [netcdf, grib]
# grib_template:                    # merged into the anemoi grib output config
#   templates:
#     samples: ${SCRATCH}/eagle/grib-templates/samples.yaml

# Use at most one of these. Note the level suffix in variable names here.
# vars_of_interest: [2t, 10u, 10v, msl, t_500, t_850, z_500]
# vars_to_drop: [lsm, orog]

# Stochastic / ensemble models
# n_members: 4
# base_seed: 42

# patch_metadata: {}                # passed to anemoi-inference as-is

# One MPI rank per GPU, e.g.:
#   srun --ntasks=4 --gpus-per-task=1 eagle-tools inference config.yaml
use_mpi: false
log_path: eagle-logs/inference
```

### Postprocess configuration

```yaml
# For nested (global + LAM) Anemoi inference output. For every t0 this reads
#   {raw_inference_files_base_path}/{t0:%Y-%m-%dT%H}.240h.nc
# and writes two files to the *current working directory*:
#   lam_{t0}.240h.nc     LAM domain only, reshaped to a 2D grid
#   global_{t0}.240h.nc  global domain, with the LAM regridded (bilinear, xesmf)
#                        to global resolution and inserted back in
#
# Requires xesmf (conda only). All keys below are required.

start_date: "2023-01-01T00"
end_date: "2023-01-02T00"
freq: 6h

raw_inference_files_base_path: ${SCRATCH}/eagle/inference

vars_of_interest: [2t, 10u, 10v, msl, t, u, v, q, gh]
level_variables: [t, u, v, q, gh]
levels: [250, 500, 850]

# Number of grid cells in the LAM portion of the nested grid
lam_index: 1905141

# LAM grid shape for Lambert Conformal grids (e.g. HRRR).
# Set to null for a regular lat/lon LAM grid.
lcc_info:
  lat_length: 1059
  lon_length: 1799

# Regular lat/lon box (global resolution) that the LAM is regridded onto
global_info:
  res: 0.25
  lat_min: 21.0
  lat_max: 53.0
  lon_min: 225.0
  lon_max: 300.0
```

### Metrics configuration

```yaml
# Grid-cell-area-weighted RMSE and MAE versus an Anemoi target dataset,
# averaged over space, kept per initial condition (t0) and lead time (fhr).
# Outputs:
#   {output_path}/rmse.{model_type}.nc
#   {output_path}/mae.{model_type}.nc
#   {output_path}/{rmse,mae}.{model_type}.{region}.nc   (one per subregion)
#   {output_path}/subregions.{model_type}.nc            (subregion masks)

# --- Required ---
model_type: global                  # global | lam | nested-lam | nested-global
verification_dataset_path: ${SCRATCH}/eagle/data/gfs.validation.zarr
forecast_path: ${SCRATCH}/eagle/inference
output_path: ${SCRATCH}/eagle/evaluation/metrics
start_date: "2023-01-01T00"
end_date: "2023-01-31T18"
freq: 6h
lead_time: 240

# --- Optional subsetting ---
vars_of_interest: [2m_temperature, 10m_zonal_wind, 10m_meridional_wind, temperature, geopotential]
levels: [250, 500, 850]

# Regional metrics in addition to the full field ("global").
# Longitudes are in [-180, 180].
subregions:
  conus:
    latitude: [25, 50]
    longitude: [-125, -65]
  tropics:
    latitude: [-20, 20]

# --- Forecast format ---
from_anemoi: true                   # false => ufs2arco-style forecast Zarr at forecast_path
# n_members: 1                      # > 1 adds ensemble metrics (spread, CRPS, ...)

# --- Nested / LAM options ---
# lam_index: 1905141                # number of LAM grid points (nested-lam / nested-global)
# lcc_info: {n_x: 1799, n_y: 1059}  # post-trim LAM grid size for LCC grids
# trim_edge: [10, 11, 10, 11]       # trim verification dataset edges
# trim_forecast_edge: [10, 11, 10, 11]

# nested-global: conservatively regrid the nested forecast to a regular grid
# forecast_regrid_kwargs:
#   target_grid_path: ${SCRATCH}/eagle/grids/global_quarter_degree.nc
#   regridder_kwargs:
#     method: conservative_normed
#     reuse_weights: true
#     filename: ${SCRATCH}/eagle/grids/conservative_lam_to_global.nc
# anemoi_reference_dataset_kwargs:  # used to build the mask on the target grid
#   dataset: ${SCRATCH}/eagle/data/gfs.zarr
# target_regrid_kwargs: {}          # same form, applied to the verification data

# --- Parallelism ---
#   srun --ntasks=8 eagle-tools metrics config.yaml
use_mpi: false
log_path: eagle-logs/metrics
```

### Spatial configuration

```yaml
# Spatial maps of RMSE and MAE per lead time, averaged over initial conditions.
# Outputs:
#   {output_path}/spatial.rmse.{model_type}.nc
#   {output_path}/spatial.mae.{model_type}.nc
# or, with keep_t0: true,
#   {output_path}/spatial.{rmse,mae}.perIC.{model_type}.nc
#
# Accepts the same grid/forecast keys as the metrics configuration above.

model_type: global                  # global | lam | nested-lam | nested-global
verification_dataset_path: ${SCRATCH}/eagle/data/gfs.validation.zarr
forecast_path: ${SCRATCH}/eagle/inference
output_path: ${SCRATCH}/eagle/evaluation/spatial
start_date: "2023-01-01T00"
end_date: "2023-01-31T18"
freq: 6h
lead_time: 240

vars_of_interest: [2m_temperature, 10m_zonal_wind, 10m_meridional_wind, temperature]
levels: [500, 850]

# Keep t0 as a dimension instead of averaging (large output, lots of memory)
keep_t0: false

from_anemoi: true
# lam_index: 1905141
# lcc_info: {n_x: 1799, n_y: 1059}
# trim_edge: [10, 11, 10, 11]
# trim_forecast_edge: [10, 11, 10, 11]
# forecast_regrid_kwargs: ...       # see the metrics configuration above
# anemoi_reference_dataset_kwargs: ...

use_mpi: false
log_path: eagle-logs/spatial
```

### Spatial forecast configuration

```yaml
# Spatial RMSE/MAE maps between two forecasts. forecast1 is the reference
# ("target"), forecast2 is the "prediction". Each may have its own model_type
# and file format. Outputs:
#   {output_path}/spatial.{rmse,mae}.{fc1_model_type}v{fc2_model_type}.fc1vfc2.nc
# or, with keep_t0: true,
#   {output_path}/spatial.{rmse,mae}.perIC.{fc1_model_type}v{fc2_model_type}.fc1vfc2.nc

output_path: ${SCRATCH}/eagle/evaluation/spatial_forecast
start_date: "2023-01-01T00"
end_date: "2023-01-31T18"
freq: 6h
lead_time: 240

vars_of_interest: [2m_temperature, 10m_zonal_wind, 10m_meridional_wind]
levels: [500, 850]

forecast1:
  model_type: global
  path: ${SCRATCH}/eagle/inference/global-run   # dir of {t0}.{lead_time}h.nc files
  from_anemoi: true

forecast2:
  model_type: nested-global
  path: ${SCRATCH}/eagle/inference/nested-run
  from_anemoi: true
  lam_index: 1905141
  horizontal_regrid_kwargs:                     # required for nested-global
    target_grid_path: ${SCRATCH}/eagle/grids/global_quarter_degree.nc
    regridder_kwargs:
      method: conservative_normed
      reuse_weights: true
      filename: ${SCRATCH}/eagle/grids/conservative_lam_to_global.nc
  anemoi_reference_dataset_kwargs:
    dataset: ${SCRATCH}/eagle/data/gfs.zarr
  # trim_edge: [10, 11, 10, 11]
  # lcc_info: {n_x: 1799, n_y: 1059}            # for lam / nested-lam

keep_t0: false

# Optional bias/variance decomposition: writes a per-t0 signed-difference Zarr
# (truncated to max_fhr) plus bias/variance/rmse maps.
# decompose:
#   enabled: true
#   max_fhr: 48
#   zarr_path: ${SCRATCH}/eagle/evaluation/spatial_forecast/diff.perIC.fc1vfc2.zarr

use_mpi: false
log_path: eagle-logs/spatial_forecast
```

### Spectra configuration

```yaml
# Power spectra of the forecasts, averaged over initial conditions.
# Output:
#   {output_path}/spectra.{model_type}.nc

model_type: global                  # global | lam | nested-lam | nested-global
forecast_path: ${SCRATCH}/eagle/inference
output_path: ${SCRATCH}/eagle/evaluation/spectra
start_date: "2023-01-01T00"
end_date: "2023-01-31T18"
freq: 6h
lead_time: 240

vars_of_interest: [2m_temperature, 10m_zonal_wind, 10m_meridional_wind]
levels: [500, 850]

min_delta_lat: 0.0003               # parameter for the spectrum computation
# fhr_select: [24, 120, 240]        # only compute at these lead times
# member: 0                         # ensemble member to use

from_anemoi: true
# lam_index: 1905141
# lcc_info: {n_x: 1799, n_y: 1059}
# trim_forecast_edge: [10, 11, 10, 11]
# forecast_regrid_kwargs: ...       # required for nested-global, see the metrics configuration above
# anemoi_reference_dataset_kwargs: ...

use_mpi: false
log_path: eagle-logs/spectra
```

### Figures configuration

```yaml
# Side-by-side maps of target vs. prediction at one time (end_date) from the
# forecast initialized at start_date. Output per variable (and level):
#   {output_path}/{variable}[.level{level}].{t0}.{tf}.jpeg
#
# Plot defaults (colormaps, limits, units, projection) live in
# src/eagle/tools/config/defaults.yaml and can be overridden here.

model_type: global
forecast_path: ${SCRATCH}/eagle/inference
output_path: ${SCRATCH}/eagle/figures
start_date: "2023-01-01T00"         # forecast initialization (t0)
end_date: "2023-01-03T00"           # valid time that gets plotted
lead_time: 240

# Passed to anemoi.datasets.open_dataset to load the target data
verification_dataset_kwargs:
  dataset: ${SCRATCH}/eagle/data/gfs.validation.zarr

vars_of_interest: [2m_temperature, 10m_wind_speed, temperature]
levels: [850]

model_name: "EAGLE"
target_name: "GFS Analysis"

from_anemoi: true
# member: 0
# lam_index: 1905141
# lcc_info: {n_x: 1799, n_y: 1059}
# trim_forecast_edge: [10, 11, 10, 11]

fig_kwargs:
  dpi: 150
  projection: Robinson
  cartopy_features:
    coastlines:
      resolution: "50m"
    borders:
      edgecolor: gray
      linewidth: 0.5

per_variable_kwargs:
  2m_temperature:
    vmin: -30
    vmax: 40

# Optional contour overlay, e.g. 500 hPa geopotential on every map
# contours:
#   variable: geopotential
#   level: 500
#   levels: 12
#   colors: black
#   linewidths: 0.6
#   clabel: true
```

### Movies configuration

```yaml
# Same keys as the figures configuration above; every timestamp between
# start_date and end_date is animated. Output per variable (and level):
#   {output_path}/{variable}[.level{level}].{t0}.{tf}.gif / .mp4

model_type: global
forecast_path: ${SCRATCH}/eagle/inference
output_path: ${SCRATCH}/eagle/movies
start_date: "2023-01-01T00"         # forecast initialization (t0), first frame
end_date: "2023-01-11T00"           # last frame
lead_time: 240

verification_dataset_kwargs:
  dataset: ${SCRATCH}/eagle/data/gfs.validation.zarr

vars_of_interest: [2m_temperature, 10m_wind_speed]

model_name: "EAGLE"
target_name: "GFS Analysis"

fig_kwargs:
  dpi: 100
```

### Observation metrics configuration

```yaml
# Verify forecasts against conventional observations (radiosondes, surface
# stations) from NNJA (nnja_ai.DataCatalog). Forecasts are interpolated to
# observation locations; RMSE, MAE, bias and count are computed per lead time.
# Output:
#   {output_path}/{metric}.convobs.{model_type}[.{region}].nc
#
# Observation datasets / QC variables: src/eagle/tools/config/obs_metrics.yaml

forecast_path: ${SCRATCH}/eagle/inference
output_path: ${SCRATCH}/eagle/evaluation/obs_metrics
start_date: "2023-01-01T00"
end_date: "2023-01-31T12"
freq: 12h                           # radiosondes are mostly 00z / 12z
lead_time: 240

model_type: global

# Derived wind_speed / 10m_wind_speed need their components listed too
vars_of_interest:
  - temperature
  - geopotential_height
  - specific_humidity
  - zonal_wind
  - meridional_wind
  - wind_speed
  - 2m_temperature
  - 10m_zonal_wind
  - 10m_meridional_wind
  - 10m_wind_speed
levels: [250, 500, 850]             # hPa; default is all forecast levels

temporal_window: 30min              # +/- window matching obs to valid time
max_qc_value: 2                     # keep obs with PREPBUFR QC flag <= this

subregions:
  conus:
    latitude: [25, 50]
    longitude: [-125, -65]

from_anemoi: true
# n_members: 1                      # > 1 adds spread, CRPS, ensemble-mean scores
# lam_index: 1905141
# lcc_info: {n_x: 1799, n_y: 1059}
# trim_forecast_edge: [10, 11, 10, 11]
# forecast_regrid_kwargs: ...       # required for nested-global, see the metrics configuration above
# anemoi_reference_dataset_kwargs: ...

use_mpi: false
log_path: eagle-logs/obs_metrics
```

### Prewxvx configuration

```yaml
# Convert forecasts to regular 2D grids with metadata for wxvx/MET.
# Reads  {forecast_path}/{t0}.{lead_time}h.{ext}
# Writes {output_path}/{model_type}.{t0}.{lead_time}h[.timestep_{time}][.variable_{var}].{ext}

forecast_path: ${SCRATCH}/eagle/inference
output_path: ${SCRATCH}/eagle/wxvx/forecasts
model_type: global                  # global | lam | nested-lam | nested-global
lead_time: 240
start_date: "2023-01-01T00"
end_date: "2023-01-31T18"
freq: 6h

# --- Optional ---
format: netcdf                      # netcdf | zarr | grib (input and output)
from_anemoi: true
vars_of_interest: [2m_temperature, temperature, geopotential]
levels: [500, 850]
rename_to_longnames: false
# member: 0

per_timestep: false                 # one file per output time
per_variable: false                 # one file per variable
chunks:
  time: 1

# LAM only: rename x/y coordinates to longitude/latitude
rename_curvilinear_coords_to_latlon: true

# Extra metadata added to the output
attributes:
  dataset:
    title: "EAGLE forecast for wxvx"
  variables:
    2m_temperature:
      units: K

# lam_index: 1905141
# lcc_info: {n_x: 1799, n_y: 1059}
# trim_forecast_edge: [10, 11, 10, 11]
# forecast_regrid_kwargs: ...       # required for nested-global, see the metrics configuration above
# anemoi_reference_dataset_kwargs: ...

use_mpi: false
log_path: eagle-logs/prewxvx
```

### Postwxvx configuration

```yaml
# Gather wxvx/MET continuous statistics (_cnt.txt) into one NetCDF per
# variable with dimensions (t0, fhr). Reads
#   {work_path}/run/stats/{YYYYMMDD}/{HH}/{fhr:03d}/{stat_prefix}_{var}_{fhr:02d}0000L_{valid}V_cnt.txt
# and writes
#   {work_path}/{variable}.nc
# Missing files are logged and filled with NaN. MPI is not supported.

work_path: ${SCRATCH}/eagle/wxvx/run-global   # the wxvx workdir
start_date: "2023-01-01T00"
end_date: "2023-01-31T18"
freq: 6h

leadtimes:
  start: 6
  end: 240
  step: 6

stat_prefix: grid_stat_eagle
variable_prefixes:
  - T2M
  - SPFH2M
  - U10M
  - V10M
  - T_P850
  - HGT_P500
```

### Performance heatmap configuration

```yaml
# Full annotated version: src/eagle/tools/config/performance_heatmap.yaml
#
# input_path/ contains one directory per model, e.g.
#   nested_eagle_global_2025/rmse.convobs.nested-global[.conus].nc
#   gfs_2025/rmse.convobs.global[.conus].nc

metric: rmse
input_path: /path/to/scores
output_path: /path/to/plots

require_exact_time_match: true
# years: [2025]
# months: [1, 2, 12]
# start_date: "2025-01-01"
# end_date: "2025-12-31"

# Only needed if directory names differ from the defaults
# models:
#   gfs:
#     directory: my_gfs_scores

plots:
  - candidate_model: nested_eagle_global
    baseline_model: gfs
  - candidate_model: nested_eagle_global
    baseline_model: aifs
```

### Performance violin configuration

```yaml
# Full annotated version: src/eagle/tools/config/performance_violin.yaml

metric: rmse
input_path: /path/to/scores
output_path: /path/to/plots

require_exact_time_match: true
equal_samples: true

plots:
  - title: "Forecast RMSE Guidance: All Responses"
    regions: [global, conus]
    lead_hours: [24, 240]
    models: [nested_eagle_global, gfs, aigfs, aifs]
  - title: "CONUS, first 48 hours"
    regions: [conus]
    lead_hours: [0, 48]
    models: [nested_eagle_lam, gfs, hrrr]
```
