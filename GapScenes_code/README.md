# GapScenes

## Dataset construction and technical validation

This package accompanies the 990-patch GapScenes dataset from eight forest sites in the United States and France. It contains the processing and U-Net routines adapted for the public file layout, together with the compact arrays used to evaluate the models. Run the commands from the folder containing `reproduce.py`. If you downloaded the entire repository, open `GapScenes_code/` first. Use a new output directory for each dataset version.

## Choose a workflow

| Goal | Files needed | Start here |
|---|---|---|
| Reproduce Tables 1–3 and the pooled results | This repository, including `benchmark/`, and NumPy | Section 1 |
| Check the dataset | The relevant data packages and matching Figshare documentation | Section 2 |
| Run inference with the 21 trained U-Net models | The test data, matching documentation and [GapScenes_weights_v9.zip](./GapScenes_weights_v9.zip) in this folder | Section 3 |
| Retrain the models | Training data and documentation, plus test data for evaluation | Section 4 |
| Rebuild labels or seasonal composites for a parent tile | Original aligned source inputs or access to Earth Engine, depending on the step | Section 5 |

The Figshare dataset identifier is [10.6084/m9.figshare.35310457](https://doi.org/10.6084/m9.figshare.35310457). The DOI resolves once the record is public. Section 1 works offline with the packaged predictions and reference arrays.

## Patch identifiers

The French patch identifiers combine the IGN LiDAR HD canopy height tile identifier with a one-based row and column. US patch identifiers retain the NEON parent tile key and use the same row and column convention. The predictions, training windows and patch index use the same identifiers.

## Reference labels

Labels at each of the three resolutions use the class that covers the largest area in each pixel. The benchmark arrays, trained weights and evaluation masks correspond to these labels. Use the patch index and data packages from the same release.

## 1. Reproduce the tables offline

With Python 3.11 and NumPy, run the following commands. No imagery, network access, model weights or GPU is needed for this step.

~~~
python -m pip install numpy
python verify.py
python reproduce.py
~~~

The expected summary is **42 model/test combinations, 197 test patches, 122,391 eligible pixels**. The reference file contains all 198 held-out patches. One has no pixels satisfying the common evaluation criteria.

| Output in `results/` | Contents |
|---|---|
| `table1.csv` | Counts by site, country and split, including sites without test tiles |
| `table2.csv` | Within-country scores for seven inputs in each country |
| `table3.csv` | Gap precision, recall and F1 for both transfer directions, one row per direction and input |
| `pooled.csv` | Scores for models trained on both countries |
| `metrics_42.csv`, `confusion.csv` | Unrounded metrics, cover fractions and confusion matrices, with reference classes in rows |
| `detection_overlap.csv` | Gap pixels detected by both AEF and S1 + S2, by one model or by neither |
| `patch_cover.csv`, `gap_statistics.csv` | Patch-level cover and summaries of label area and complete gap objects |

The 10 m reference and prediction maps are in `benchmark/predictions/`. Each NPZ stores `ids` and 198 arrays of 25 × 25 cells per input. The reference key is `target`. In prediction keys, `_plus_` represents a plus sign. Class codes are Forest 0, Gap 1, Other 2 and Ignore 255. Evaluation excludes Ignore. Metrics are computed from pooled pixel counts for each test country. The three-class mean IoU is the arithmetic mean of class-specific IoUs.

The compact patch index in `benchmark/patches.csv` preserves the original split and order. The area summaries use the 1,735 complete gaps in `benchmark/gap_object_areas.csv`, derived from the dataset metadata. Overall gap cover uses all valid 0.1 m labels. The 100 patches contributing to the high-cover summary are ranked by gap fraction.

## 2. Check the released rasters

Use Python 3.11 in a separate environment and run `python -m pip install -r requirements.txt`. For training or inference, also install PyTorch 2.7.1 with CUDA support. The raster checks do not import PyTorch.

Set `GAPSCENES_DATASET` to the folder containing **Data** and **Documentation**. If unset, the default is `dataset/` inside the code folder. Keep `Documentation/patch_index.csv` and `Documentation/GapScenes_metadata.zip` in place. Preserve the original subdirectories under `Data/`. The reader supports the 31 independent data ZIPs or their contents extracted beside each ZIP. Extracted files take precedence. Use `archive_summary.csv` to locate the data packages. If an older `file_manifest.csv` is already extracted, replace it with the one inside the matching metadata ZIP or use a clean dataset directory.

**US training RGB only.** Download all nine volumes (`GapScenes_RGB_US_train.part01.rar` through `GapScenes_RGB_US_train.part09.rar`) into one folder and extract once from part 01 using a RAR5-compatible extractor. Place the 536 TIFFs inside the extracted `GapScenes_RGB_US_train` folder directly under `Data/US/image/RGB/train/`, without the extra folder level. For example, the first path should end in `train/2024_BART_7_313000_4875000_r01_c01.tif`. The Python reader opens ZIP archives and extracted TIFFs. RAR volumes require extraction before use. The default test-set check and inference on the held-out patches do not require any training RGB files.

For the PowerShell example below, put `GapScenes_data/` next to the repository folder. It should contain both `Data/` and `Documentation/`.

~~~
$env:GAPSCENES_DATASET = (Resolve-Path ../GapScenes_data).Path
python model/check_release.py
python model/check_release.py --split all --full
~~~

On Linux or macOS, use `export GAPSCENES_DATASET="$PWD/../GapScenes_data"`. The default check uses the 10 m labels, S1, S2, AEF and paired mask of each test patch. It checks parent-tile assignment and separation, georeferencing, input validity, patch counts and agreement with the stored evaluation reference. The full check reads nine rasters per patch, validates class codes and reconstructs the paired mask. Use `--limit 2 --full` for a short trial. The scripts read the dataset without modifying it. Run Python with assertions enabled.

At 1 m, the paired mask requires valid CHM and label values and at least 95 valid RGB/label pairs among 100 fine cells. At 10 m, each test pixel requires at least 95 paired 1 m cells, a valid reference class, a complete AEF vector and at least one valid seasonal composite from each Sentinel sensor. The expected counts are 82,391 pixels in the US and 40,000 in France.

## 3. Run inference with the saved weights

The [trained weights](./GapScenes_weights_v9.zip) are included alongside `reproduce.py`. Download the test data for all five imagery sources, labels, masks and documentation from Figshare. Set `GAPSCENES_DATASET` as in section 2. Extract the ZIP once into the parent directory so that `GapScenes_weights/` and `GapScenes_code/` are adjacent. Set `GAPSCENES_RUN` to the extracted folder containing `checkpoints/` and `manifest.csv`.

In PowerShell, run the first command only if you have not already extracted the weights. On Linux or macOS, use `unzip GapScenes_weights_v9.zip -d ..` and `export GAPSCENES_RUN="$PWD/../GapScenes_weights"` instead of the first two lines.

~~~powershell
Expand-Archive -LiteralPath ./GapScenes_weights_v9.zip -DestinationPath ..
$env:GAPSCENES_RUN = (Resolve-Path ../GapScenes_weights).Path
python verify.py ../GapScenes_weights
python model/load_model.py
python model/infer.py
python reproduce.py --predictions ../GapScenes_weights/predictions --output results_inference
~~~

The loading test runs on CPU. Full inference and training use an NVIDIA GPU. Inference writes four NPZ files to the run directory and replaces any previous predictions there. It leaves the saved weights and benchmark arrays unchanged. The country codes are `america` for the US, `france` for France and `pooled` for joint training. Transfer uses the model and normalisation statistics from the training region without fine-tuning.

## 4. Retrain the models

Select an empty run directory and allow at least 20 GB for cached training windows, plus space for the dataset and outputs. Existing final weights are skipped. Start in a fresh directory when changing input files.

~~~
$env:GAPSCENES_RUN = Join-Path $PWD "run_new"
python model/train_satellite.py
python model/train_airborne.py prep america france pooled
python model/train_airborne.py train america france pooled
python model/infer.py
python reproduce.py --predictions run_new/predictions --output results_retrained
~~~

All 792 training patches and 198 test patches retain their parent-tile assignments. The airborne cache uses the 2,364 original 96 m training windows in `benchmark/windows.csv`. Satellite training uses the original 250 m patches. The four satellite configurations are S1, S2, S1 + S2 and AEF. Seasonal validity channels accompany S1 and S2. The three airborne configurations are RGB, CHM and RGB + CHM. RGB uses the 0.1 m labels. The other airborne configurations use the 1 m labels. Probabilities are averaged over valid cells before classification at 10 m. The RGB model first aggregates to 1 m.

| Setting | Satellite | Airborne |
|---|---|---|
| Epochs | 36 | 24 |
| Batch size | 24 | 6 |
| Optimiser | AdamW | AdamW |
| Learning rate | 0.001 | 0.001 |
| Weight decay | 0.0001 | 0.0001 |
| Seed | 42 | 42 |
| Samples per epoch | All eligible training patches | 240 US, 120 France or 360 pooled windows |

The objective averages weighted cross-entropy and multiclass Dice loss. Evaluation uses the final epoch. See `model/common.py`, `model/native_rgb.py` and `model/airborne_budget.py` for architecture, loss and sampling details.

The original training environment used Python 3.9.23, PyTorch 2.7.1+cu128, CUDA 12.8, NumPy 1.24.3 and Rasterio 1.4.3 on an NVIDIA GeForce RTX 4060. The packaged workflow was checked with Python 3.11.15 and the versions in requirements.txt on the same GPU type. Hardware, batch size and numerical precision can affect individual classifications. The archived predictions retain the exact inputs for the published metrics.

## 5. Reuse the construction routines

The public dataset starts with completed annotations, clipped rasters and metadata. The following utilities document the computational steps upstream of that release. Rebuilding a parent tile requires the original aligned inputs, including the reviewed polygons and the source validity grid. Manual interpretation, expert review and upstream provider downloads are separate steps. Use the supplied data for sections 1–4.

Run the local tests with `python construction/test_construction.py`. To process a parent tile, substitute its ID and source filenames in these examples. Choose an empty destination.

~~~
python construction/patches.py --tile 2024_BART_7_313000_4875000 --rgb rgb.tif --chm chm.tif --source-mask source_labels.tif --vectors reviewed.gpkg --field target_class --output built
python construction/objects.py --tile 2024_BART_7_313000_4875000 --source-mask source_labels.tif --vectors reviewed.gpkg --field target_class --patches built --output areas.csv
~~~

The source RGB tile is a north-up 1 km orthophoto with three uint8 bands at 0.1 or 0.5 m. The aligned source label grid defines the valid extent with codes 0, 1 and 2. All other values are invalid. The CHM uses a 0.5 or 1 m grid. Supply a projected polygon layer with numeric class 1 or 2. Use `--field class_id` if applicable and `--layer` to identify a layer in a multi-layer file. The scripts use the retained patch positions from the index and write intermediate outputs by variable and patch ID.

Other takes precedence over Gap. Unassigned valid area is Forest. The code calculates class areas at polygon boundaries independently for each grid, assigns the class with the largest area and marks ties as Ignore. The 1 and 10 m grids require at least 95% valid cover. The 1 m grid additionally requires a valid CHM. The object script merges intersecting or touching gaps within the parent tile, excludes objects touching the tile edge or overlapping invalid cells, and retains areas of at least 1 m².

The optional `construction/seasonal.py` uses Google Earth Engine. Install `earthengine-api` and `requests`, authenticate with your own account and supply your own Earth Engine project. Only run it to generate new composites.

~~~
python construction/seasonal.py --tile 2024_BART_7_313000_4875000 --project YOUR_PROJECT_ID --output built
~~~

It uses the indexed sensor years, generates monthly Sentinel medians in memory and writes four seasonal composites per sensor and the annual AEF embedding. Winter includes January, February and December of the same year. Live catalogue revisions may affect later exports. The released rasters are the fixed inputs for reproduction.
