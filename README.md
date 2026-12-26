# hivis-orient

Recovers the **view orientation** of USGS HIVIS hydrologic cameras: azimuth (yaw), elevation (pitch), roll, and horizontal field of view (HFOV). It combines camera metadata with an analysis of the historical imagery: the sun, sun glint, shadows, and scene geometry.

NIMS/HIVIS metadata gives each camera's location, timezone and a free-text description, but no orientation. This pipeline pulls each camera's metadata and a sample of clear-sky (and some overcast) historical frames from public USGS sources. Several independent evidence modules then each produce a likelihood over azimuth or a direct geometric fit. Their results are combined into an estimate with credible intervals, a confidence class and a breakdown by evidence source.

## Install

With a plain virtual environment (pip only):

```bash
python -m venv .venv
.venv/Scripts/activate                       # Windows; use .venv/bin/activate elsewhere
pip install -e ".[dl,dev]"                   # drop dl for the core pipeline only
```

Or with conda:

```bash
conda env create -f environment.yml          # core: numpy/scipy/opencv/pvlib/...
conda activate hivis-meta
# optional deep-learning extras (sky/water segmentation, GeoCalib gravity + FOV):
conda install -c conda-forge "pytorch=*=cpu*" torchvision
pip install transformers "geocalib @ git+https://github.com/cvg/GeoCalib.git"
```

SegFormer and GeoCalib run on an NVIDIA GPU when the installed PyTorch is a CUDA build, otherwise on the CPU. `HIVIS_DEVICE=cpu` forces the CPU. In a plain environment on Windows, a CUDA build is installed with, for example:

```bash
pip install "torch==2.16.0+cu132" "torchvision==0.29.2+cu132" --index-url https://download.pytorch.org/whl/cu132
```

On an RTX 3080 Ti this cut the processing of a 1,487-frame camera from 17 s to 14 s, and from 43 s to 29 s with 4 workers at once, with the same estimate. Each batch worker loads its own copy of the models and uses about 1.4 GB of GPU memory. A worker that runs out of GPU memory logs a warning and continues on the CPU, with the same results.

In a conda environment on Windows, install PyTorch from **conda-forge**, not pip. The pip wheel conflicts with conda-forge's OpenMP/MKL DLLs (`DLL load failed while importing _C`). A plain venv doesn't have this problem. The `dl` extra is optional: without it, the pipeline still runs, falling back to a heuristic sky mask, a vertical-vanishing-point gravity estimate and default priors.

## Usage

`hivis-orient` and `python -m hivis_orient` are equivalent. Use the latter if policy blocks the console-script `.exe` on Windows.

```bash
hivis-orient catalog                     # camera list -> data/catalog.{parquet,csv}
hivis-orient pilot --n 25                # stratified pilot set -> pilot_cameras.txt
hivis-orient analyze IL_Lick_Creek_near_Woodside
hivis-orient run --cams pilot_cameras.txt                      # serial run over a list
hivis-orient --output-dir outputs_noprior run --cams pilot_cameras.txt --no-metadata-prior
hivis-orient --output-dir outputs_noprior validate             # vs directions stated in camDesc
hivis-orient summarize
hivis-orient run --cams terrain_cameras.txt --no-dem           # skip E7 (no 3DEP requests)
hivis-orient --output-dir outputs_cw evaluate                  # score the fusion with calibrations hidden
hivis-orient --output-dir outputs_cw fit-reliability           # refit fusion/reliability.json
hivis-orient height IL_Lick_Creek_near_Woodside                # camera height, from the finished orientation
hivis-orient horizon IL_Lick_Creek_near_Woodside               # check the pitch against sky and water
hivis-orient footprint IL_Lick_Creek_near_Woodside             # map the ground it sees, with probabilities
```

`terrain_cameras.txt` lists mountain and volcano cameras with sky in view, used to exercise E7.

### Batch runs over the network

```bash
hivis-orient --output-dir outputs_all batch --dry-run          # selection, time and disk estimate
hivis-orient --output-dir outputs_all batch --workers 4        # every eligible camera; resumable
hivis-orient --output-dir outputs_all batch --retry-failed     # rerun only the failures
hivis-orient batch --states AK,HI --limit 20 --workers 2       # a random subset of some states
```

- **Selection.** Without `--cams`, `batch` takes every *eligible* camera in the catalog: newest image at most `--active-days` (30) old, located, not hidden, and not pan-tilt-zoom (a moving view has no fixed orientation). `--min-history-days`, `--states` and `--limit` narrow it.
- **Workers.** Each camera runs in one of `--workers` processes, and models load once per process. `--workers 1` runs in the main process. The workers share one set of request slots per API host, so the batch as a whole sends API requests no faster than a single run, and a worker can use the slots the others leave idle. S3 image downloads use up to 8 threads per worker and at most 32 in total, which also limits `--workers` to 32.
- **Resuming.** Each camera writes `<output>/<camId>/_status.json` and a `run.log`. The status is `ok`, `no_data` or `failed`, with a note or the error, the duration and the package version. `no_data` means no frames could be sampled, for example from a camera that uploads only one image a day (sampling needs at least two daylight frames on a clear day). A rerun skips `ok` and `no_data` cameras; `--force` reruns them and `--retry-failed` reruns failures. `batch_status.csv` and `summary.csv` are rewritten at the end, also after Ctrl-C.
- **Disk.** A camera's downloaded frames are deleted once it finishes (`--keep-images` keeps them). The frame manifest stays, so a rerun fetches the same frames. DEM grids and map tiles are kept. No new camera starts while free space on the data drive is below `--min-free-gb` (20).

Global options:

- `--data-dir` (default `./data`, the download cache)
- `--output-dir` (default `./outputs`)
- `--lookback-days` (default 365)
- `--reliability FILE` (the fusion's reliability table; default the packaged `fusion/reliability.json`)
- `-v` (verbose logging)

`analyze`, `run` and `batch` also take `--no-resample` (no targeted re-sampling, see Calibration) and `--reviewed-positions` (use reviewed camera positions, see Fusion).

Without a key, NIMS allows 2,000 requests per hour per IP address and answers `429 OVER_RATE_LIMIT` beyond that. The pipeline therefore spaces keyless NIMS requests at least 1.9 s apart in aggregate over all batch workers, and it lists a camera's frames one calendar quarter at a time instead of one day at a time. That is about 5 listing requests per camera instead of about 65. A quarter that hits the listing limit is split in half until it fits. Closed quarters are cached.

The optional `WATERDATA_API_KEY` environment variable takes your own api.data.gov key, which has a higher limit; NIMS requests are then spaced 0.25 s apart. The pipeline works without one. The camera-height tool's gauge requests go to the same host, with the same key and spacing. Whenever a server makes the pipeline wait (a request limit, or a `Retry-After` reply), a warning with the server's name and the length of the wait is logged; without a key such waits may take many minutes.

## Data sources (public, no credentials)

| Source | Use |
|---|---|
| NIMS API `https://api.waterdata.usgs.gov/nims/v0/` (`cameras`, `listFiles`) | camera metadata; image filenames per time window (UTC in the filename) |
| S3 `https://usgs-nims-images.s3.amazonaws.com/{overlay,720,thumbnail}/{camId}/` | images (720p used by default) |
| NLDI `https://api.water.usgs.gov/nldi/` | NHD flowlines at the gauge, giving the local downstream flow bearing |
| NHD MapServer `https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6` | high-resolution flowlines near the camera, used for the flow bearing where NLDI has none (Alaska, many Wisconsin gauges) |
| USGS water data API `https://api.waterdata.usgs.gov/ogcapi/v1/` (`continuous`, `monitoring-locations`, `time-series-metadata`) | gauge datum and stage at the frame times, for the camera-height water level |
| Open-Meteo archive (ERA5) | hourly cloud cover, used to pick clear and overcast days |
| USGS National Map `USGSImageryOnly` tiles | orthoimagery for the field-of-view map |
| USGS 3DEP `3DEPElevation/ImageServer/exportImage` | bare-earth DEM around the camera for E7 (≈6 m to 3 km, ≈40 m to 25 km), and 1 m lidar within 400 m for camera height |

All requests are cached under `data/`, throttled, and sent with a generic User-Agent. DEM grids carry a cache version in their file name (`..._v2.npz`), so grids made by older code are fetched again rather than reused.

## Pipeline

1. **Sampling** (`ingest/sampler.py`): about 2 clearest days per month and about 1 overcast day per season within the lookback window, ranked by Open-Meteo cloud cover and direct-radiation fraction. All daylight frames on those days are used, at ≥10 min spacing.
2. **View epochs** (`ingest/epochs.py`): per-day median images are aligned with ORB + RANSAC similarity transforms. A shift >2% of the width, rotation >1° or scale change >2% starts a new epoch (camera bumped or re-aimed). A changed image size also starts one. Each epoch is analysed separately; an epoch without a calibration can take its orientation from one that has it (`fusion/transfer.py`, below).
3. **Preprocessing**:
   - a mask for the burned-in overlay and logo
   - a mask for statically saturated pixels
   - sky and water masks (SegFormer-B2 ADE20K, majority vote over median images)
   - an intrinsic-image shading ratio `log(I_t / g_t / Ref)` and per-frame shadow fraction
4. **Evidence modules**:

| ID | Module | Constrains | Idea |
|---|---|---|---|
| E1 | `metadata_prior` | yaw (prior) | Phrases in `camDesc` (cardinal / up- or downstream / bank) combined with the NHD flow bearing, as von Mises priors. When the description has no up/downstream phrase, the camera name is read too ("… Upstream", "Downstream View"; not "Downstream of …", which is a location). The flow bearing comes from NLDI, else from NHD high-resolution flowlines, preferring the river named in the metadata |
| E2 | `sun_detect` | yaw, pitch, roll, f | Saturated blobs with bloom in the sky, matched to the solar ephemeris (NREL SPA via pvlib). Bright spots that stay put while the sun moves are discarded |
| E3 | `glint` | yaw, pitch, roll, f | Specular glitter on water, at the mirrored sun direction (az, −el) |
| E4 | `illumination_stats` | yaw | Sky saturation peaks when the sun is near the optical axis (glare). The visible-shadow fraction (from a per-day lit reference) varies with the sun's angle to the axis; both signs of that trend are kept as separate components, because on sun-calibrated cameras shadows were *less* visible when facing the sun twice as often as more (flare and auto-exposure lift them). The fusion weights glare and each shadow sign by its fitted reliability |
| E5 | `shadow_vp` | yaw axis (exact 180° ambiguity) | LSD on shading-ratio images. Shadows of vertical objects meet at the vanishing point of the anti-solar azimuth. The likelihood is exactly symmetric under a 180° turn (*axial*), so E5 constrains the axis of view, never which way along it |
| E6 | `gravity` | pitch, roll, HFOV | GeoCalib (ECCV 2024), corrected for its bias on HIVIS scenes, with a cross-check from the vertical vanishing point; then bounded by the image (see below) |
| E7 | `skyline_dem` | yaw (pitch, HFOV) | The terrain horizon rendered from 3DEP is matched to the skyline in the sky mask (see below) |

   **E7 terrain skyline** (`evidence/skyline_dem.py`, `geometry/horizon.py`, `api/dem.py`):
   - Rays are marched from the camera (DEM height + 5 m) through a fine and a coarse DEM in the local UTM zone. The horizon is the maximum apparent elevation, with earth curvature, refraction (k = 0.13) and UTM grid convergence applied. Terrain closer than 200 m is ignored, because NIMS coordinates can be tens of metres off. Rays that reach open water see the sea horizon.
   - The image skyline is the lower edge of the sky region in each column, passing through the overlay boxes but never ending on one.
   - Yaw only adds a constant to the azimuth of every skyline ray, so the match is a 1-D circular search. Pitch is profiled as an elevation offset. Roll, HFOV and k1 are marginalised over prior samples: tight ones from the sun/glint calibration when it was accepted (E7 runs after it), otherwise broad ones around E6.
   - The likelihood is one-sided. Trees, bridges and buildings may sit anywhere above the bare-earth horizon at no cost, while terrain poking into the sky is penalised.
   - A match is used only if the terrain horizon in the fitted view has at least 2° of relief. Smaller bumps are comparable to the 0.3–0.5° residual floor; tree lines over low bluffs fit them in several directions.
   - **Lens check:** the match is repeated with the HFOV off by ±5°. On a smooth, low-relief skyline (one broad bluff), the match can slide along the feature to absorb a small error in image scale. In the pilot, Fremont's skyline yaw moved 21° when its calibrated HFOV changed by 4.5°, with a confident-looking peak both times. A match is robust only if its yaw moves 5° or less and its peak margin stays at 6 nats or more. Otherwise E7 is kept as a coarse cue with a 15° systematic error instead of 3°, and it does not count as a fitted skyline.
   - Columns are tempered to one independent column per 5° of skyline. If yaws more than 15° apart fit within 3 nats of each other, the module reports "ambiguous skyline" and is not used. This is common for gentle skylines when HFOV and pitch are unknown.

   **E6 geometry prior** (`evidence/gravity.py`):
   - Against 327 accepted sun/glint calibrations, GeoCalib read the pitch about 7° too high (error sd 8°, against the 3° floor once used) and the HFOV about 26° too narrow, with little correlation (0.42). Its pitch is therefore corrected by a regression (calibrated ≈ 0.92 × GeoCalib − 9°, sd 8°). Its HFOV mostly reverts to the mean for the frame's aspect ratio, a proxy for the camera hardware (about 78° for 16:9, 85° for 4:3, sd 15°). Its roll sd is floored at 2.5°, the robust spread of its roll error. The coefficients are in `fusion/reliability.json` and are refitted by `fit-reliability`. `orientation.json` keeps GeoCalib's raw values (`geocalib_pitch_deg`, …).
   - The pitch prior, from any source, is then truncated to the range the image allows before the yaw is known, by moment matching. The sky's lower edge cannot be below the lowest possible horizon (the sea-level horizon from 30 m, −0.2°), and water cannot be above 0°. Both tests use the central columns, at the HFOV ±2 sd, keeping the weaker bound (`pitch_bounds` in E6's output). This is the yaw-free part of the horizon check below.
5. **Calibration** (`fusion/calibrate.py`):
   - RANSAC over sun/glint detections, then a robust least-squares fit of (yaw, pitch, roll, log f) on angular residuals. The soft-L1 loss applies to the detections only; the weak priors from E6 stay Gaussian, so the fit cannot discount them as outliers. A roll measured by E6 (GeoCalib or the vertical vanishing point) also bounds the fit to ±3 sd (1° floor): with tens of detections the data outweigh one prior term, and spurious glint (sunlit gravel, scattered glitter) could otherwise be fitted by tilting the camera. `orientation.json` records the bounds and whether roll ended on one. A radial distortion term `k1` (one-parameter division model, x_n = x_d / (1 + k1 r_d²)) is added once there are 20 or more inliers. Unlike the polynomial model, it gives every pixel up to 90° off-axis a ray, so strong barrel distortion does not fold back inside the frame. The reported HFOV/VFOV is the true angle between the rays through opposite image edges, not the pinhole value 2·atan(W/2f).
   - Acceptance needs consistency (enough inliers, several days, a spread of solar azimuths, a small RMS) **and** a permutation null test. Detections are randomly re-paired with other detections' sun positions and the fit is re-run 5 times. The real inlier count must be at least 1.5× and at least 4 more than the best shuffled count. This rejects static highlights, clouds and glitter, which fit equally well after shuffling.
   - Acceptance also needs a **sun track**: at least 4 pairs of consecutive same-day inliers, at most 2 h apart, where the predicted sun moves visibly (≥ 2% of the image width). At least 70% of these pairs must move through the image in the predicted direction (cosine > 0.5). Isolated detections only test positions, and a flexible camera (roll, focal length, k1) can fit those by chance even when it beats the shuffled fits. Cameras that photograph once or twice a day therefore cannot reach class A from the sun alone.
   - **Targeted re-sampling.** In the batch, half the epochs had a fit rejected only for want of data, most often for lack of a sun track: a median of 0 track pairs, 1–2 inliers per day, mostly glint, and mostly hourly cameras. For a tight fit (rms within the limit) that passed or did not reach the permutation null, the rejected camera model predicts on which other clear days of the epoch the sun would be in the sky region, or its glint on the water. Up to 12 such days with at least 2 predicted frames are fetched (the predicted frames and one neighbour either side), and the calibration is repeated on all detections. The prediction only chooses where to look: a wrong fit predicts frames in which nothing is found, and the acceptance tests are unchanged. The new frames are added to the manifest, so a rerun uses them as ordinary frames and does not re-sample. `resampling` in the calibration's output records the result, with the fit before.
6. **Fusion** (`fusion/posterior.py`, `fusion/reliability.py`):
   - Sums the yaw log-likelihoods on a 1° grid, and adds the calibration term (sd ≥ 1°) when that fit is accepted.
   - Before summing, each statistical curve (E4's glare and two shadow components, E5, E7) is calibrated by its **reliability**: tempered by τ, convolved with a systematic-error kernel of width sd, and mixed with a flat outlier share ε, `L = (1 − ε)·q + ε`. The outlier share bounds how strongly one module can pull the result when it is wrong for a camera. The values depend on a coarse **context bin** of the scene: how much sky is in view (E4), how many moving shadow edges were found (E5), whether E7's lens check passed. They are fitted by maximum likelihood of the known yaw on epochs with an accepted calibration (`fit-reliability`, below) and stored in `fusion/reliability.json`. A component whose fitted information is not significant is not used. E7's own widening to 15° when its lens check fails is kept. Each metadata directive (E1) is a similar mixture, with a spread and an outlier share fitted per kind (cardinal phrase, up/downstream phrase, name tag, bank, river in view).
   - The yaw has an **axis** and a **sense** (which way along the axis), and the modules constrain them differently. E5 is axial: it supports the axis only. For every other module, `sense_margin_nats` in `modules_vs_final` is how much it prefers the result to the opposite direction. `p_opposite_direction` in the estimate is the posterior mass within 45° of the opposite direction.
   - Confidence classes:
     - **A**: the sun/glint geometric calibration was accepted. A marginal fit, with fewer than twice the permutation-null inliers, also needs an image cue that agrees within 30°; otherwise it is reported as B and flagged.
     - **B**: the orientation was carried over from a class A epoch of the same camera (below); or two or more informative image cues agree with the result (E5 on the axis); at least one non-axial image cue prefers this direction to the opposite one by 1 nat and none prefers the opposite; `p_opposite_direction` ≤ 0.1; and the 95% interval is ≤ 120° wide. Under the earlier rule (any two agreeing cues), 270 of 281 class-B epochs in the batch were E4 + E5. E5 agrees with either direction, and E4's shadow term chose the wrong one on two thirds of the sun-calibrated cameras, so the median error of the reviewed class-B results was 134°.
     - **C**: weak or ambiguous image evidence. When the axis is supported but the direction is not, the result is flagged with the opposite azimuth to check.
   - **Reviewed positions** (`--reviewed-positions`, off by default): the camera position from `reviews/orientation_reviews.csv`, where there is one, replaces the NIMS position for the flow bearing, the river-in-view term and E7. A camera with no reviewed position of its own takes that of a camera with the same NIMS coordinates (within 5 m), typically two cameras given the gauge's coordinates. Only positions are taken from reviews, never azimuths.

## Outputs

**Orientation carried between epochs** (`fusion/transfer.py`). Where one epoch of a camera is class A and another has no accepted calibration, SIFT features of their day medians are matched (burned-in text masked) and turned into rays with the calibrated lens. A turn of the camera is a single rotation of all these rays. Up to 40 pairs of days are compared, half the closest in time and half in season. The rotation is used only if at least 3 pairs with 60 matches in total agree within 2°, and these outnumber the matches of the pairs that disagree by 2 to 1. The epoch then gets its yaw, pitch, roll and lens from the calibrated one, with an error of at least 1.5°, `geometry_source` `carried_calibration` and class B. Between two calibrated epochs the same comparison is a check, and a difference of more than 5° is flagged. On Sacramento, Fox and Trinity Rivers (six transfers between class A epochs) it agrees with the independent calibrations to within 2.5°. A camera that was moved to another place, or got another lens, is not covered beyond the matches then failing to agree.

**Level check** (`pitch_bounds.level_check`, in `orientation.json`): the final camera model must not put sky below, or water above, any possible horizon. Where it does by more than 2° in at least a quarter of the image's columns, the epoch is flagged "horizon looks wrong". Unlike the horizon check below it looks at the whole width, so it finds a wrong roll. The class is unchanged.

`outputs/{camId}/epoch{k}/`:

- `orientation.json`: the estimate (azimuth with 68%/95% arcs, elevation, roll and HFOV with standard deviations, confidence, flags), the full camera model, per-module summaries and agreement with the final result, and validation fields.
- `yaw_evidence.png`: compass plot of each module's likelihood and the fused posterior.
- `sun_track_overlay.png`: predicted sun and glint tracks (solstices and equinox), horizon line and compass ticks on a median frame. This is a quick visual check.
- `illumination_stats.png`: glare and shadow features against sun azimuth relative to the view.
- `skyline_match.png`: the 3DEP horizon projected with E7's best fit over a median frame, plus the horizon profile with the fitted skyline rays.
- `fov_map.png`: view wedge and 95% interval on USGS orthoimagery, with the NHD downstream bearing.
- `masks.png`, `sun_glint_inliers.csv`.
- `likelihoods.npz`: each module's raw yaw curve (before the reliability calibration), and E4's components, on the yaw grid, and the fused `posterior`. With `orientation.json`'s `context` (the scene features that choose the reliability bins), it lets the fusion be refitted and re-run offline.

Re-analysing a camera removes the results of epochs that the new run no longer finds.

`outputs/summary.csv` has one row per camera and epoch. `validation.csv` is written by `validate`.

## Fitting and evaluating the fusion

```bash
hivis-orient --output-dir outputs_cw evaluate                  # cross-validated, calibrations hidden
hivis-orient --output-dir outputs_cw evaluate --reliability-table src/hivis_orient/fusion/reliability.json
hivis-orient --output-dir outputs_cw fit-reliability --geometry-source outputs_all
```

An accepted sun/glint calibration fixes the yaw to about 1°, so those epochs are ground truth for everything else. `evaluate` hides each calibration and fuses the remaining modules from the saved curves. That is the situation of every camera without a calibration. It scores the result against the calibration, and also against reviewed azimuths for epochs without one. By default it cross-validates: cameras are split into 5 folds, and each fold's reliability table is fitted without that fold's cameras. The same epochs are also scored under the earlier rules (fixed systematic-error widths, E4's shadow term with its original sign, class B from any two agreeing cues). It writes `evaluation.csv` with one row per epoch.

`fit-reliability` fits the table on all of them and writes `fusion/reliability.json` (or `--out`). `--geometry-source` adds output directories for the GeoCalib regressions only, since those need no saved curves. `--with-reviews` also fits on reviewed azimuths. That makes the reviews training data, so leave it off when they are to validate.

Calibrated cameras see the sun, so they look higher and wider than average. The context bins are there to keep the fitted values from depending on that, but reviewed non-calibrated cameras remain the check that matters.

### Results (December 2026)

The shipped table was fitted on `outputs_cw`. That run covered 478 cameras: every camera with an accepted calibration in `outputs_all`, the reviewed cameras, 100 randomly chosen cameras whose calibration failed the sun-track test, and 60 others. It gave 327 calibration-truth epochs on 299 cameras, plus 18 reviewed epochs without a calibration. The GeoCalib regressions come from `outputs_all`. Error is the absolute yaw error. A flip is an error over 135°.

| truth | rules | within 20° | within 45° | flips | median error |
|---|---|---|---|---|---|
| calibration (n = 327, 5-fold by camera) | new | 55% | 66% | 17% | 13.7° |
| | earlier | 29% | 39% | 40% | 98.2° |
| calibration, metadata prior off | new | 50% | 62% | 21% | 20.0° |
| | earlier | 24% | 32% | 47% | 124.4° |
| review (n = 18, not used in fitting) | new | 67% | 83% | 6% | 15.9° |
| | earlier | 22% | 33% | 44% | 115.1° |

Class B is now rarer and much more reliable. With calibrations hidden, the new rules give B to 30 epochs: 87% are within 20° and 3% are flips. The earlier rules gave B to 117 epochs: 27% within 20° and 50% flips. `p_opposite_direction` is roughly calibrated: epochs with p ≤ 0.1 flip 5% of the time, 0.1–0.3 flip 17%, and 0.3–0.5 flip 44%.

The earlier rules here already use the corrected GeoCalib geometry, so the comparison measures only the change in fusion.

The fitted table:

- **E4:** the positive-sign shadow term is unused in every bin, the negative-sign term is kept, and glare is unused when the sky is 2–15% of the frame.
- **E5:** sharpened (tau 2, sd 3°).
- **E1 directives:** small outlier fractions (2–5%) on top of their own widths.
- **E7:** keeps its defaults. On calibration-truth epochs its curve was computed with the calibrated geometry, so it is left out of the fit.

Targeted re-sampling ran on 97 epochs whose fit failed only the track or consistency test. 46 of them had no clear day with the sun or glint predicted in view. The other 51 gained a median of 24 frames, and 4 then passed. The count of calibrated cameras was unchanged at 299: 4 cameras gained a calibration (3 of them through re-sampling) and 4 lost one. Each of the 4 losses sits at the null-test threshold (`n_inliers ≥ max(1.5·null, null + 4)`), where the slightly different geometry prior moves the null maximum by one inlier.

## Reviewing results

```bash
hivis-orient --output-dir outputs_all review          # opens http://127.0.0.1:8765/
```

`review` serves a local page, reachable only from this computer. It lists every analysed camera epoch, with filters for confidence class and review state. For each epoch the page shows:

- an interactive map on USGS imagery, with the pipeline's view wedge, its 95% interval, the bearings stated in the description, and an arrow pointing upstream on the nearest NHD flowline. The flowline comes from NLDI, which has none for Alaska, Hawaii or Puerto Rico;
- frames from the camera, shown in a "Map + camera" split view or on their own. The page shows one frame per sampled day of the epoch, taken from the frame manifest. It opens on the clear-day frame with the sun highest. Your browser loads each frame at full resolution from the public NIMS S3 bucket, so frames need not be cached locally. The sun's direction for the shown frame is drawn on the map. `[` and `]` step through the frames, and clicking a frame enlarges it. Without a manifest, the page shows the saved median frame from `sun_track_overlay.png` instead;
- the pipeline's `fov_map.png`;
- the other figures, which open full size when clicked;
- the result and warnings of the last `footprint` run, if there is one. The list starts with the views that need attention (⚠), and can show only those. The page says when a review has changed since that run.

The map shows an aerial photo of about 0.4 m per pixel within 400 m of the camera (NAIP, or USGS's slower "NAIP Plus" where NAIP has none, as in Alaska) over the 2 m tiles. The server fetches one image per camera and keeps it in `data/cache/aerial`. The first view of a camera can take 5–10 s, or a minute with NAIP Plus; the next camera's image is loaded ahead. Lidar relief can be switched on in the layer control.

To record a review:

- Choose a flag: OK, wrong or unsure. For "wrong", tick what is wrong: position, azimuth or tilt. `footprint` gives a part that is wrong and has no better value a wide error (any direction, 50 m per axis, or 8° of tilt) and the status "check".
- Click the map to set a reviewed azimuth (drawn in orange). Drag the camera, or Shift+click, to move it. The green area is the level ground in view up to 100 m, for the azimuth, position and height in the form.
- Set how far off the position can be, in metres (the dotted circle). It starts at 10 m when you move the camera. Without a reviewed position it applies to the published one.
- Give the height above the water if you can judge it; `footprint` then uses it (± 30% unless you set a tolerance) instead of a fitted or assumed height. What the camera is mounted on is only recorded.
- Copy the position, or everything, from another period of the same camera.
- Add a comment, then save. "Undo last save" (`Ctrl+Z`) steps back through the saves made since the page was opened.

**Match points** (`L`) finds the azimuth from landmarks. Click the same thing in the photo and on the map: a bridge pier, a building corner, a bend in the bank. One point gives an azimuth, with the camera where it is placed. Three give the azimuth and the position, or two where the sun calibration already gives the azimuth. Only horizontal directions are used, because the landmarks' heights are not known, and the pitch, roll, field of view and lens come from the pipeline. The tolerances are two standard deviations, assuming clicks good to 0.5° in the photo and 2 m on the map, and grow where the points disagree. In simulations the true value was within them 92–100% of the time. The points themselves are not saved.

Reviews are written to `reviews/orientation_reviews.csv`. A flag-only row (no azimuth) keeps the pipeline's azimuth. The position tolerance (`position_tol_m`) is used by `footprint` and `horizon`; the height fit always searches the same area around the position. Keyboard: `J`/`K` next and previous, `1`/`2`/`3` flags, `M` map or figure, `L` match points, `Ctrl+Z` undo, `Ctrl+Enter` save and next. `#camId/epoch` in the URL opens that epoch. Options are `--port`, `--reviews FILE` and `--no-browser`.

## Camera height, horizon check and footprints

Two tools run on finished orientation results. Both read the finished results in `--output-dir` (or `--source`; `--fallback` names a second directory for cameras without a finished result in the first) and the frame manifest, download a few clear midday frames into `data/cache/height_frames`, and segment sky and water on median images. Where `reviews/orientation_reviews.csv` has a reviewed azimuth or position, it replaces the pipeline's.

```bash
hivis-orient --output-dir outputs_all height CAM_ID ...        # or --cams FILE; writes outputs_all_height
hivis-orient --output-dir outputs_all horizon CAM_ID ...       # writes outputs_all_horizon
hivis-orient --output-dir outputs_all footprint CAM_ID ...     # writes outputs_all_footprint
```

### Camera height (`hivis-orient height`)

Estimates the height of the camera above the ground where it is mounted. This is a prototype: treat its heights as provisional.

- The visible shoreline is matched against 3DEP 1 m lidar within 400 m of the camera (≈6 m beyond, to 3 km). The fit varies height, water level, and small offsets of the camera position and yaw (pitch comes from the orientation result; the yaw stays within two standard deviations of it), scoring the match of predicted and segmented water (shoreline F-score × IoU).
- The water level comes from the NWIS gauge at the frame times where the gauge's datum is published (NGVD29 is converted to NAVD88 with VERTCON). Otherwise it is bounded by the lidar's flattened water surface. Where the gauge reads below the lidar water, the lidar water is lowered to match.
- Fits are flagged rather than dropped when they are weak: a poor shoreline match, a height at the edge of the search, a gauge level far from the lidar water, or **far shoreline only**, where a 1° pitch error moves the height by more than 30% or 4 m. Only heights noted as **fitted** are given for the TAT-C catalog. A weak shoreline match (shoreline F × IoU below 0.6 over the whole image) is not one of them: small changes of the inputs then move the height by more than its interval. Neither is a camera fitted less than 1 m above the ground under it, nor a height whose interval is more than 5 m wide ("wide interval; height not reliable"). In a sample of 37 cameras this last rule sets aside three heights, one of them almost certainly wrong (20 m, interval 15–39 m, where the size of rocks and driftwood in the photo suggests about 5 m) although all four sets of frames gave 19–21 m.
- **Frame check:** a height that comes out as **fitted** is fitted again on three more sets of frames, taken from different days (no day is in two of these sets). It stays **fitted** only if at least 3 of the 4 fits are; otherwise it is noted as "depends on the frames used; height not reliable" and not given for TAT-C. A set without enough frames counts as not fitted. The four heights and their range are in `height.json` (`frame_check`). On the 12 sample cameras, fitted heights varied by about 1.3 m between sets, and one view was fitted on only 1 of 4. Only views that come out as fitted get the extra fits; these views take about four times as long. The check shows whether a height depends on the frames; it cannot show an error common to all of them, such as a wrong pitch or field of view.
- `--yaw-check` adds a full-circle yaw scan of the shoreline match. It is a diagnostic only and off by default: it disagreed with every orientation that was confirmed by eye, so it raises no flag, and it adds 10–17 s per fit.
- Heights are given against the ground of the TAT-C HIVIS catalog at the gauge position (`--tatc-table`, default: the sibling `tatc` repository's `hivis.csv`), so that `ground + height` is the camera's elevation. The catalog's vertical datum is respected; Hawaii's local mean sea level is kept as given, and Guam, American Samoa and the Northern Mariana Islands are not converted.
- `--no-gauge` uses the lidar water surface only.
- `--workers` cameras (default 4) run at once. They share about one thread per physical CPU core, so more workers do not overload the machine.

Writes `height.json` and `height_fit.png` per epoch, and `height_summary.csv`. Rerunning some cameras into the same `--out` replaces their rows in the summary and keeps the others; the horizon check does the same.

### Horizon check (`hivis-orient horizon`)

Bounds the pitch error of a camera model from the image itself, using the central columns of the image, where the lens model matters least:

- **Skyline**: the lower edge of the sky cannot be below the bare-earth terrain horizon, since trees and buildings only raise it. The horizon is rendered from 3DEP for a camera 30 m above the ground and terrain beyond 200 m, both of which can only lower it. Because NIMS positions can be tens of metres off and cameras often sit in valleys along the river, the horizon is the lowest seen from positions within 40 m (for a reviewed position, within its tolerance: 10 m unless the review says otherwise). A median skyline below it means the pitch is **too steep** by at least the difference.
- **Water**: water cannot appear above the horizon. A median water top above 0° means the pitch is **too shallow** by at least that much.

Together these bound the correction `c_min ≤ c ≤ c_max` (degrees, added to the pitch). The verdict is consistent, too steep, too shallow, inconsistent (the bounds conflict by more than 2°), or no skyline or water. Writes `horizon.json` and `horizon_check.png` per epoch, and `horizon_summary.csv`.

### Footprint maps (`hivis-orient footprint`)

For simulations that sample the cameras (such as TAT-C observing system simulation experiments), what matters is the ground a camera sees and how far to trust it, not its angles. `footprint` draws 500 camera models from the azimuth posterior, the pitch, roll and field of view with their errors, the height above a level plane, and the position. The share of draws that see a 5 m cell is the probability that the camera sees it. A camera that could face either way gets a two-sided map rather than a wedge that is wrong half the time.

- **Assumptions:** a flat, level plane with nothing in the way: banks, trees and bridges are not modelled. Ground beyond 100 m does not count (`--max-range`), which is the radius TAT-C uses for HIVIS now. The height is a reviewed one if there is one, else a **fitted** one from the `_height` directory, else 5 m (68%: 3–8 m). Published positions are taken to be good to 15 m per axis (one standard deviation). For reviewed ones it is half the review's position tolerance, so 5 m for the default of 10 m. These are judgements, not measurements.
- **Per epoch:** `footprint.geojson` (the camera, the best-estimate polygon, the areas seen with probability ≥ 0.25, 0.5 and 0.75, and an equal-area disk), `footprint_cells.csv` (latitude, longitude and probability of each cell) and `footprint.png`.
- **For all epochs:** `footprints.geojson` (all best-estimate polygons) and `footprint_summary.csv`. `overlap_30m` and the like are the expected share of the footprint that a simulation with cells of that size puts in the right cells, and `min_cell_m` is the smallest size where it reaches 0.8. `disk_latitude`, `disk_longitude` and `disk_radius_m` are for tools that take only a point and a radius.
- **Checks:** `status` is "check" where the level check (above) fails, where the photo is at least 30% water but the lidar map shows less than 0.3 times as much where the camera should be looking (the position or direction is wrong), where a reviewer says something is wrong without giving a better value, or where the camera model sees no ground in range. After a failed water check `min_cell_m` is empty, since the camera may be anywhere nearby. "not fully checked" means that there was too little sky or water in view, or that the frames were not available. `--no-checks` skips the frames.

On 20 class A epochs with their calibration hidden, the maps are roughly calibrated: cells given 10–20% were seen 14% of the time, and cells given over 80% at least 95%. Their Brier score within 100 m is 0.12, against 0.23 for the best-estimate wedge alone and 0.79 for the full 100 m disk. Position and height errors were simulated in this test from the same assumptions, so it tests only the direction and lens. Typically, a class A footprint is usable from 100 m cells and a class C one from 250–500 m cells.

## Conventions

- Azimuth is in degrees clockwise from **true** north.
- Elevation is positive when the camera looks up.
- Positive roll means the image content appears rotated clockwise.
- HFOV is the full horizontal angle of the pinhole model, with the principal point at the image centre.

## Tests

```bash
pytest -q
```

The tests cover:

- camera-model round trips
- synthetic sun and glint calibration with outliers and barrel distortion (must recover the camera within 1–1.5° and 3° HFOV)
- rejection of random detections spread over many days (the permutation null test)
- the static-highlight filter, and view-epoch splitting (only on confident view changes)
- synthetic pole-shadow vanishing points
- the description and camera-name parsers, and the NHD flow-direction fallback
- the roll bound under a measured roll prior
- camera height: synthetic shorelines, the gauge water level, lidar water carving, and the far-shoreline label; NWIS parsing and datum shifts; the TAT-C export
- carrying an orientation between epochs of synthetic scenery, and declining other scenery
- footprint maps: a known wedge, a two-sided one, the level and water checks, and the files written
- the horizon check on a synthetic plain, and its yaw-free pitch bounds catching too steep and too shallow priors
- the parallel and pruned per-frame stages against plain reference versions, and the request pacing and download limit shared by batch workers
- the reliability calibration (outlier share bounds a confident curve; unused components left out; E7's own widening kept), the exact axial symmetry of E5, class B needing a direction cue and failing on a contradicting one, the GeoCalib correction, pitch truncation, E1 directive mixtures, which rejected fits ask for re-sampling, the day selection of targeted re-sampling, fitting the table from synthetic known yaws (outlier share recovered, noise rejected, the wrong shadow sign turned off), and reviewed and co-located positions
- E7: yaw recovery from a synthetic mountain skyline (with unknown pitch, roll, HFOV and distortion, and with a tree line), ambiguity on a periodic horizon, the lens check (passes a sharp mountain skyline, flags a smooth bluff), the overlay-aware skyline extraction, and DEM ray marching with grid convergence

## Validation (pilot)

There is no surveyed ground truth. `validate` compares estimates made **without** the metadata prior against these proxies:
- a reviewed azimuth from `reviews/orientation_reviews.csv` (reviews flagged "unsure" are left out). Reviews are used only for validation, never as a prior
- a cardinal direction stated in `camDesc`
- an up/downstream phrase combined with the NHD flow bearing

Both proxies are noisy. On the pilot, several of them were shown to be wrong by visual checks: some descriptions say "north" for cameras that look across a north-flowing river. Treat a class-A disagreement as a prompt for a visual check, using `sun_track_overlay.png` and `fov_map.png`, rather than as an error.

## Limitations

- The E4 and E5 statistics are tempered to account for temporal autocorrelation, but their intervals are approximate. Treat class B/C intervals as indicative.
- Glint assumes horizontal, reasonably calm water. Sun detection needs the sun, or its glint, to be in frame at some time of year.
- GeoCalib's uncertainties are floored (pitch ≥3°, roll ≥1°, HFOV ≥10°) because HIVIS scenes are out of its training domain.
- E7 needs terrain against the sky. Many HIVIS cameras look down at the channel and show no sky, and much of the network is in low relief, so E7 is often unavailable. Without a sun/glint calibration, gentle skylines are usually ambiguous because HFOV and pitch trade off against yaw. 3DEP is bare earth and may predate glacier or landslide changes.
- The camera coordinates in NIMS are sometimes the gauge's coordinates. The weak "river in view" prior is therefore used only when the camera is 25–1000 m from the flowline.
