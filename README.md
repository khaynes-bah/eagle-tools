# eagle-tools

Tools for processing and evaluating anemoi-based EAGLE ML models

## ⚠️  Disclaimer ⚠️

This package is pip-installable, but it is more in the form of research code
rather than well-documented and tested software.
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
| `plotting` | `figures`, `movies` | `pip install 'eagle-tools[plotting]'` |
| `evaluation` | `metrics`, `spatial`, `spectra` | `pip install 'eagle-tools[evaluation]'` |
| `aml` | `amlsync` (sync MLflow logs to Azure ML) | `pip install 'eagle-tools[aml]'` |
| `all` | everything pip-installable | `pip install 'eagle-tools[all]'` |

You can combine groups, e.g. `pip install 'eagle-tools[plotting,evaluation]'`.

A couple of dependencies are only available on conda and are therefore **not**
pulled in by any extra:
- `xesmf` — required by the `postprocess` command
- `mpi` / `mpi4py` — required for MPI-parallelized `metrics` / `spectra` runs

### Install as a user

The package requires Python >= 3.10.
Since some dependencies are only available on conda, it's recommended to create
a conda environment for all dependencies.
Note that this package is not (yet) available on conda, but it can still be
installed via pip.

Note also that the module load statements are for working on Perlmutter, and
would need to be changed for different machines.

```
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

It is sometimes necessary to install anemoi, ufs2arco, and eagle-tools repos so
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

```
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

```
pip install -e ".[dev]"
coverage run -m pytest -m unit
coverage report
```

CI runs the same commands in the environment defined in
`.github/environment.yaml`.


## Usage

Every command except `amlsync` takes a single YAML config file:

```
eagle-tools <command> config.yaml
```

Ready-to-edit example configs for every command live in [`examples/`](examples/).
Full documentation of each config option is available with
`eagle-tools <command> --help`.

| Command | Description | Extra | Example config |
| --- | --- | --- | --- |
| `inference` | Run anemoi-inference over many initial conditions | `eagle-pipeline` | [inference.yaml](examples/inference.yaml) |
| `postprocess` | Split/regrid nested output into LAM and global files | `all` + `xesmf` | [postprocess.yaml](examples/postprocess.yaml) |
| `metrics` | Area-weighted RMSE and MAE vs. a target dataset | `evaluation` | [metrics.yaml](examples/metrics.yaml) |
| `spatial` | Spatial maps of RMSE and MAE | `evaluation` | [spatial.yaml](examples/spatial.yaml) |
| `spatial-forecast` | Spatial RMSE/MAE between two forecasts | `evaluation` | [spatial_forecast.yaml](examples/spatial_forecast.yaml) |
| `spectra` | Power spectra | `evaluation` | [spectra.yaml](examples/spectra.yaml) |
| `figures` | Target vs. prediction maps at one time | `plotting` | [figures.yaml](examples/figures.yaml) |
| `movies` | Target vs. prediction animations | `plotting` | [movies.yaml](examples/movies.yaml) |
| `obs-metrics` | Verify forecasts against observations | `evaluation` | [obs_metrics.yaml](examples/obs_metrics.yaml) |
| `prewxvx` | Prepare forecasts for wxvx | `eagle-pipeline` | [prewxvx.yaml](examples/prewxvx.yaml) |
| `postwxvx` | Gather wxvx statistics | `eagle-pipeline` | [postwxvx.yaml](examples/postwxvx.yaml) |
| `performance-heatmap` | Regional improvement heatmaps | `plotting` | [performance_heatmap.yaml](examples/performance_heatmap.yaml) |
| `performance-violin` | All-response violin plots | `plotting` | [performance_violin.yaml](examples/performance_violin.yaml) |
| `amlsync` | Sync offline MLflow logs to Azure ML | `aml` | (command-line options) |

### Conventions shared by most commands

- **Dates:** `start_date`, `end_date` and `freq` define the initial conditions
  (t0) via `pandas.date_range`. `lead_time` is the forecast length in hours.
- **Forecast files:** with `from_anemoi: true` (default), forecasts are read
  from `{forecast_path}/{t0:%Y-%m-%dT%H}.{lead_time}h.nc`, which is the layout
  `inference` writes. With `from_anemoi: false`, `forecast_path` is a
  ufs2arco-style forecast zarr store.
- **`model_type`:** one of `global`, `lam`, `nested-lam` (LAM part of a nested
  model) or `nested-global` (nested model regridded to a regular global grid).
  Nested models need `lam_index` (number of LAM grid points). Lambert
  Conformal LAM grids need `lcc_info: {n_x: ..., n_y: ...}`. `nested-global`
  also needs `forecast_regrid_kwargs` and `anemoi_reference_dataset_kwargs`
  (see [metrics.yaml](examples/metrics.yaml)).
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

Runs [anemoi-inference](https://anemoi.readthedocs.io/projects/inference/en/latest/)
once per initial condition, loading the model from `checkpoint_path` only once.
Initial conditions come from the anemoi dataset described by
`input_dataset_kwargs`.

```
eagle-tools inference examples/inference.yaml
srun --ntasks=4 --gpus-per-task=1 eagle-tools inference examples/inference.yaml   # one GPU per rank
```

- Output: `{output_path}/{t0}.{lead_time}h[.member{NNN}][.lam].{nc|zarr|grib}`
- `output_format`: `netcdf` (default), `zarr`, `grib`, or `tee` with a
  `tee: [netcdf, grib]` list. Use `grib_template` to configure GRIB encoding.
- `vars_of_interest` / `vars_to_drop` (only one) use anemoi names with a level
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

```
eagle-tools postprocess examples/postprocess.yaml
```

### Averaged Error Metrics

Grid-cell-area-weighted RMSE and MAE against the anemoi dataset at
`verification_dataset_path`, averaged over space and kept per t0 and lead time.

```
eagle-tools metrics examples/metrics.yaml
```

- Output: `{output_path}/{rmse,mae}.{model_type}.nc`
- `subregions` adds regional files `{metric}.{model_type}.{region}.nc` plus a
  mask file `subregions.{model_type}.nc`.
- `n_members > 1` adds ensemble metrics such as spread and CRPS.
- `forecast_regrid_kwargs` / `target_regrid_kwargs` evaluate on a common grid.

### Spatial Error Metrics

Same inputs as `metrics`, but averages over initial conditions rather than
space, producing maps per lead time.

```
eagle-tools spatial examples/spatial.yaml
```

- Output: `{output_path}/spatial.{rmse,mae}.{model_type}.nc`, or
  `spatial.{rmse,mae}.perIC.{model_type}.nc` with `keep_t0: true` (large).

### Spatial Error Between Two Forecasts

Spatial RMSE/MAE where `forecast1` is the reference and `forecast2` the
prediction. Each forecast block has its own `model_type`, `path`,
`from_anemoi`, `lam_index`, `trim_edge`, `lcc_info` and regrid options.

```
eagle-tools spatial-forecast examples/spatial_forecast.yaml
```

- Output: `{output_path}/spatial.{rmse,mae}.{fc1_type}v{fc2_type}.fc1vfc2.nc`
- `decompose: {enabled: true, max_fhr: 48}` also writes a per-t0 difference
  zarr and bias/variance/RMSE decomposition maps.

### Power Spectra

Power spectrum of the forecasts, averaged over initial conditions. No
verification dataset is needed.

```
eagle-tools spectra examples/spectra.yaml
```

- Output: `{output_path}/spectra.{model_type}.nc`
- Options: `min_delta_lat` (default 0.0003), `fhr_select`, `member`.

### Verify Against Observations

Interpolates forecasts to conventional observations (radiosondes and surface
stations from NNJA via `nnja_ai.DataCatalog`), applies PREPBUFR QC filtering,
and computes RMSE, MAE, bias and count per lead time. Observation sources are
configured in `src/eagle/tools/config/obs_metrics.yaml`.

```
eagle-tools obs-metrics examples/obs_metrics.yaml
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

```
eagle-tools prewxvx examples/prewxvx.yaml
# ... run wxvx ...
eagle-tools postwxvx examples/postwxvx.yaml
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

```
eagle-tools figures examples/figures.yaml
eagle-tools movies examples/movies.yaml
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

```
eagle-tools performance-heatmap examples/performance_heatmap.yaml
eagle-tools performance-violin examples/performance_violin.yaml
```

Fully annotated configs are also packaged in
`src/eagle/tools/config/performance_heatmap.yaml` and
`src/eagle/tools/config/performance_violin.yaml`. Both read one `input_path`
root and write to one `output_path`. Each model only needs a directory name
for the common layout. Standard model labels, colors, filename patterns,
regions, variables and levels have built-in defaults, and can be overridden
in YAML when needed.

Expected input layout:

```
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

```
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

```
eagle-tools amlsync \
    --offline_path /path/to/training/logs/mlflow \
    --local_id <18-character experiment ID> \
    --remote_name <AML experiment group>
```
