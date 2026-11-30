# MycoMorph

Bacterial microscopy pipeline and morphological-profiling workbench with a PyQt6 desktop GUI.

MycoMorph takes raw Zeiss CZI plates or TIFF images from focus picking, through Cellpose-SAM segmentation and cell-quality filtering, to per-cell morphology features and fluorescent foci detection. The Analysis page compares morphological profiles across experiments. It was built around *M. tuberculosis* imaging: the bundled cell-quality classifier was trained on Mtb cells. The other stages are not species-specific.

Everything runs from one desktop app. It includes **ModelPrep**, the labeller and trainer for the cell-quality classifier: you label cells from a run's crops, train a classifier, and use it on the Classify page. The same functionality is also available as Python packages (`mycomorph.core`, `mycomorph.modelprep`) and command-line tools.

## Contents

- [Install](#install)
- [Update](#update)
- [Using the app](#using-the-app)
- [Pipeline stages](#pipeline-stages)
- [Output folder](#output-folder)
- [Models](#models)
- [ModelPrep: label cells and train the classifier](#modelprep-label-cells-and-train-the-classifier)
- [Analysis and the morphology library](#analysis-and-the-morphology-library)
- [Command line](#command-line)
- [Configuration](#configuration)
- [Development](#development)
- [Building a desktop bundle](#building-a-desktop-bundle)
- [Releases](#releases)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## Install

### For end-users (Windows and macOS)

You don't need to install Python. Download the latest release from the [Releases](https://github.com/timdewet/MycoMorph/releases) page.

**Windows:**

1. Download `MycoMorph-windows.zip`.
2. Unzip it anywhere (e.g. `C:\Program Files\MycoMorph\`).
3. Double-click `MycoMorph.exe`.

**macOS (Apple silicon):**

1. Download `MycoMorph-macos.zip` and unzip it.
2. Move `MycoMorph.app` to your Applications folder.
3. The app is not signed or notarised, so macOS blocks the first launch. Double-click it once and dismiss the warning, then open **System Settings > Privacy & Security**, scroll to the message about MycoMorph, and click **Open Anyway**. (On macOS 14 and earlier you can instead Control-click the app and choose **Open**.) You only need to do this once.

The first segmentation run downloads a few hundred MB of Cellpose model weights to `~/.cellpose/` (`%USERPROFILE%\.cellpose\` on Windows), so it needs internet access once. After that the app works offline.

The Windows bundle runs on the CPU only. To use an NVIDIA GPU, [install from source](#for-developers-from-source) with the CUDA build of PyTorch. The macOS app uses the Apple-silicon GPU (MPS).

The same download also opens ModelPrep: see [Launching ModelPrep](#launching-modelprep).

### For developers (from source)

This works on macOS, Linux, and Windows. You need Python 3.10 or newer.

```bash
git clone https://github.com/timdewet/MycoMorph.git
cd MycoMorph
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -e ".[test]"
```

PyTorch and Cellpose are large, so the first install can take a while. MycoMorph uses CUDA, or Apple-silicon MPS, when PyTorch can see it. For an NVIDIA GPU, install the CUDA build of `torch`/`torchvision` from the [PyTorch install selector](https://pytorch.org/get-started/locally/) before running `pip install -e .`.

#### Optional extras

Install these alongside the core package, e.g. `pip install -e ".[foci,profiling]"`.

| Extra | Installs | Needed for |
| --- | --- | --- |
| `foci` | `bm3d`, `trackpy`, `basicpy` | BM3D denoising, the trackpy detector, and BaSiC flat-field correction in the foci stages. Each one loads only when you use it, so you can install just the ones you need. |
| `profiling` | `harmonypy` | Harmony batch correction in Analysis and `library compare-representations`. Without it, batch correction is skipped with a warning. |
| `test` | `pytest`, `pytest-qt`, `ruff`, `mypy` | The test suite and CI's static checks |

## Update

### End-users (Windows zip, macOS app)

When a newer release is available, the app shows a banner at launch. Click **View Release** to open the Releases page, then:

- **Windows:** download the new `MycoMorph-windows.zip`, unzip it over your existing `MycoMorph\` folder (replacing the old files), and double-click `MycoMorph.exe`. If Windows Explorer still shows the old icon, move the folder once or run `ie4uinit.exe -show` to refresh the icon cache.
- **macOS:** download the new `MycoMorph-macos.zip`, unzip it, and replace `MycoMorph.app` in Applications.

Your data lives outside the app and is kept: Cellpose weights in `~/.cellpose/`, the morphology library in `~/.mycomorph/`, and ModelPrep's trained models and settings in `~/.modelprep/` (under `%USERPROFILE%\` on Windows).

### Developers (from source)

```bash
git pull
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -e .
```

`git pull` on its own is not enough when `pyproject.toml`, the dependencies, or bundled data files (e.g. `src/mycomorph/core/models/`) change. Re-run `pip install -e .` as well, because editable installs don't pick up new package-data entries automatically.

The update banner only appears in the packaged app. Running from source never shows it.

## Using the app

Launch with `mycomorph` (or `python -m mycomorph`). ModelPrep has its own window: open it from the Classify page, or on its own (see [Launching ModelPrep](#launching-modelprep)). The sidebar lists the pages below. You can visit them in any order, and each stage shows **Done**, **Ready to run**, or **Needs upstream output**.

1. **Input**. Choose an input mode and an output folder.
   - **Single plate**: one or more multi-position CZIs with Zeiss well metadata. Extra CZIs must have the same channels as the first.
   - **Single file**: one CZI or TIFF, labelled with inline fields.
   - **Multiple files**: a table of CZIs and TIFFs. You can add a folder recursively, remap paths that came from another machine, and save or load the table as CSV. Rows with identical labels are pooled into one sample.

   TIFF input can be OME-TIFF, ImageJ hyperstacks, or multi-series files. The phase channel is guessed from the channel names, and you can override it.
2. **Plate layout** (Single plate mode only). Select wells by clicking or dragging, fill in *Condition*, *Reporter*, *Mutant / drug*, and *Replica*, then **Apply to selection**. Only wells with a Condition are processed. You can import, export, and validate the layout as CSV. A `plate_layout.csv` already in the output folder loads automatically.
3. **Image Processing**. These pages hold the options for Focus, Segment & Classify, Features, Fluorescent Normalisation, and Foci Detection. Each has a **live preview**: pick a sample and field of view to see the current settings applied. Segmentation runs inside a draggable ROI, and cell outlines are coloured by fate: kept, edge, debris, or rejected. On the foci pages you can drag histogram thresholds to filter detected foci without re-running detection.
4. **Run**. Tick the stages to run and press **Run pipeline**. Progress and the log appear here. **Reuse existing outputs** is on by default (see [Re-runs and provenance](#re-runs-and-provenance)).
5. **Analysis**. Explore the results (see [Analysis](#analysis-and-the-morphology-library)).

For single-plane images, untick **Focus** and keep **Split**. Z-stacks need Focus.

## Pipeline stages

| Stage | Default | What it does |
| --- | --- | --- |
| Split | on | Writes one TIFF per well or sample without focus picking. It is skipped when Focus is ticked, because Focus writes the same per-sample files. |
| Focus | on | Collapses each Z-stack to one in-focus image per field of view. Modes: extended depth of field (default), per-tile, or whole-field. The ensemble metric is the default; six single metrics are also available. You can also save Z-maps or a MIP companion channel. |
| Segment | on | Runs Cellpose-SAM on the phase channel and appends a `BinaryMask` channel to each image. Options: diameter, minimum size, flow and cell-probability thresholds, GPU. Pixel size is read from the metadata. |
| Classify | on | A rule-based edge and debris filter, plus an optional CNN cell-quality classifier. Cells it rejects are removed from the mask. |
| Features | off | Measures each cell's morphology (MicrobeJ-style shape descriptors plus sub-pixel midline measurements) and intensity, and makes QC plots. It also saves cell crops to HDF5 (on by default), and can optionally register the run in the [morphology library](#analysis-and-the-morphology-library). |
| Fluorescent Normalisation | off | Prepares fluorescence channels for foci detection with one of: none (default), top-hat, Gaussian low-pass, Richardson–Lucy, BM3D, BM3D + deconvolution, or BaSiC. Can also subtract spectral crosstalk. Foci Detection reads its output, so run it first; the `none` method passes images through unchanged. |
| Foci Detection | off | Finds fluorescent foci in each cell using one of seven detectors: DoG, LoG, trackpy, h-maxima (default), wavelet, radial symmetry, or bacteroidal. Options include an SNR floor, sub-pixel refinement, and splitting merged foci. The defaults (h-maxima at prominence 10 × MAD, SNR ≥ 3.5, splitting on, no normaliser) scored best against hand-clicked foci. **Save filter…** and **Label foci…** keep threshold choices and manual labels alongside the run. |

### Re-runs and provenance

With **Reuse existing outputs** on, a re-run picks up where the last one stopped:

- From Segment onwards, each output has a `<file>.provenance.json` sidecar. It records a digest of the input file, stage options, channels, and classifier weights. An output is reused only if the digest still matches; otherwise it is rebuilt. Outputs left half-written by an interrupted run are detected and redone.
- Split and Focus outputs are reused whenever the expected file exists. **If you change the Focus options, untick Reuse or delete the old `01_*` folder.**
- If you relabel wells, existing outputs are renamed to match the new labels instead of being recomputed.
- `run_manifest.json` records each stage's options, outputs, and timing. It also records the software versions (MycoMorph, Python, Cellpose, PyTorch, and the git commit for source installs). Versions are not part of the digest, so upgrading MycoMorph does not force recomputation.

## Output folder

Files are named `<condition>__<reporter>__<mutant_or_drug>__R<replica>`. A typical full run produces:

```
<output folder>/
├── run_manifest.json                 # options, timings, outputs, software versions
├── plate_layout.csv                  # Single plate mode (bulk_entries.csv in other modes)
├── 01_split_and_focused/             # <stem>_focused.tif (+ _zmaps.tif), <stem>__acquisition.json
│                                     #   01_focus/ or 01_split/ when only one of the two runs
├── 02_segment/                       # images + BinaryMask channel
├── 03_classify/                      # images with rejected cells removed from the mask
├── 04_features/
│   ├── <stem>.parquet / .csv         # per-cell features for each sample
│   ├── <stem>__crops.h5
│   ├── all_features.parquet / .csv   # all samples combined
│   ├── all_crops.h5
│   └── qc_plots/
├── 04b_fluorescent_normalisation/    # float32 TIFFs, __crosstalk.json
├── 04c_foci_detection/               # <stem>.parquet, one row per focus; cell_id matches 04_features within each FOV
├── 04d_foci_filtered/                # written by "Save filter…"
├── 05_foci_filters/                  # threshold JSONs for each filtered set
└── 05_foci_labels/                   # written by "Label foci…"
```

Each output file from Segment onwards also has its own `.provenance.json` sidecar (not shown above).

## Models

### Segmentation

Segmentation uses Cellpose-SAM. The default model is `cpsam`, pinned so that masks don't change when Cellpose is upgraded. `cpsam_v2` (Cellpose ≥ 4.2) is also offered, but it changes about 15% of QC-passing cells and grows cell areas by 1–4%. The bundled classifiers were trained on `cpsam` masks, so the app warns when you choose v2. The comparison is in [validation/cellpose_model_comparison/REPORT.md](validation/cellpose_model_comparison/REPORT.md).

### Cell-quality classifier

On the **Segment & Classify** page, Classify offers these choices:

- **none (rules only)**: the edge and debris filter on its own.
- **mtb-2026-11** and **msm-2026-11**: the *M. tuberculosis* and *M. smegmatis* models used in the MycoMorph paper. Each is three ImageNet ResNet18 networks trained on the June 2026 labels, and a cell's P(bad) is their mean over the 8 flips and rotations of its crop. They agree with hand labels more often than the June models (*M. smegmatis* 86.7% against 82.3% on independent test plates). They are also slower: each cell takes 24 ResNet18 passes (3 networks × 8 orientations) instead of one small-CNN pass. On an Apple M-series GPU they score about 90 cells per second, against about 13,000 for the June models; on a CPU about 7, against about 1,200. So use a GPU for large runs.
- **mtb-2026-06**: the June 2026 *M. tuberculosis* model, a small CNN trained on unbinned (0.072 µm per pixel) phase-contrast images of CRISPRi knockdown strains. Not for binned images.
- **msm-2026-06**: the June 2026 *M. smegmatis* model, a small CNN trained on unbinned images from DNA-damage experiments, including many filamenting cells.
- **custom…**: your own model, a `.pth` or a model `.json` (below). **Trained run** lists the CNN models you trained in [ModelPrep](#modelprep-label-cells-and-train-the-classifier) by name; picking one selects custom… and that model. Feature models aren't listed, because Classify can't use them. **Browse…** takes any other model file.

The June presets' `src/mycomorph/core/models/<name>_best_model.json` and the 2026-11 presets' `src/mycomorph/core/models/<name>.json` describe their training data, imaging, labels, training and intended use. Their training records and curves are in `assets/models/<name>/`, with one `seed<N>/` folder per network for the 2026-11 presets.

The 2026-11 presets are model manifests: the `.json` lists the three weight files and their SHA-256 checksums. The weights (45 MB each, 270 MB for both presets) are not in the repository but on the [models-2026-11 release](https://github.com/timdewet/MycoMorph/releases/tag/models-2026-11). The first time you classify with a 2026-11 preset, MycoMorph downloads its three files into `~/.mycomorph/models/` and keeps each only if its checksum matches. After that it works offline. To download in advance, for example before working offline, run `modelprep-cli models --download`. MycoMorph looks for the files next to the manifest, then in any folder named in the `MYCOMORPH_MODELS_DIR` environment variable (downloads go to the first one), then in `~/.mycomorph/models/`. Set `MYCOMORPH_NO_DOWNLOAD=1` to stop downloads; Classify then names any file it is missing.

Each 2026-11 model cuts a cell's crop the way its training crops were cut: *M. smegmatis* crops at 128 px; *M. tuberculosis* crops at 64 px, then upsampled to the network's 128 px.

By default, a cell is kept only if the classifier calls it good with P(good) at or above the **Confidence threshold** slider (0.5 by default; higher is stricter). Models trained in ModelPrep store a tuned decision threshold in a `training_config.json` next to the `.pth`. When that file is present, you can tick **Use the model's tuned threshold** to keep a cell only if P(bad) is below that threshold. This is off by default.

**Labeller / trainer** opens ModelPrep (next section). **Model details** shows ROC and PR curves for the selected model; the marker shows the P(bad) cutoff the current settings apply.

## ModelPrep: label cells and train the classifier

ModelPrep labels cells as good or bad and trains the cell-quality classifier that Classify uses. It works from the `04_features/all_crops.h5` that the Features stage writes when **Save HDF5 crops** is on (the default). It used to be a separate app and is now part of MycoMorph.

### Launching ModelPrep

- **From MycoMorph:** on the Segment & Classify page, click **Labeller / trainer**. ModelPrep opens in its own window on the current output folder's `all_crops.h5`, if there is one. If a pipeline run is going when you start training, you get a warning: the two share the GPU, so both run slower.
- **On its own:** run `modelprep` (or `python -m mycomorph.modelprep`). In the desktop bundle, start the app with `--modelprep`:
  - Windows: `MycoMorph.exe --modelprep` (for example as a shortcut's target).
  - macOS: `open -n -a MycoMorph --args --modelprep` (`-n` starts a new copy even if MycoMorph is already open).

Closing MycoMorph also closes its ModelPrep window. ModelPrep offers to save any unsaved labels first, and **Cancel** keeps both windows open.

### Pages

1. **Source**. Pick an `all_crops.h5` and name the model you're about to train. Labels are saved next to the HDF5 in `modelprep_labels/`. The page warns if the crops don't match what Classify sees, for example when background masking was on.
2. **Label cells**. Choose a model (a bundled preset, or one you trained) and click **Load pool**. With a model, the cells it is least sure about come first; with none, cells come in a seeded random order. Press **G** for good, **B** for bad, **U** to clear a label, and the arrow keys to move; **Save & next page** saves. You can also:
   - review a model's predictions and flip the wrong ones (**Review predictions**);
   - label into a frozen **hold-out test set**, so that metrics stay comparable from one training round to the next;
   - restrict the pool to some genes or conditions (**All cells ▾**);
   - open a cell in the inspector to see it in its original field of view;
   - check your own consistency by relabelling a blind sample (**More ▾ > Consistency check…**).

   The [labelling rubric](docs/modelprep/labelling_rubric.md) is where the lab writes down what "good" and "bad" mean.
3. **Fine-tune**. **Start training** needs at least 20 training labels. Training fine-tunes the selected model by default, reports metrics on the hold-out set when there is one, and picks a decision threshold. Without fine-tuning, **Network** chooses what to train: the small CNN (64-px crops, trained from scratch) or ResNet18 (128-px crops, starting from ImageNet weights, which torchvision downloads once). The 2026-11 presets are ResNet18. They also average three seeds, which only `modelprep-cli train --seeds` does. When the run's features table and a hold-out set are available, a feature-based model (morphology, field-of-view context, focus, and fragment features) is trained alongside it, for comparison.
4. **Models**. Lists every trained run with its metrics and ROC / PR curves. From here you can use a run for labelling, export it (**Export for MycoMorph…** copies the weights and training record to a folder you choose), delete it, or run a learning curve to see whether more labels would still help.

Trained runs are saved in `~/.modelprep/models/`: a CNN run in `<name>_<date>/` as `best_model.pth` (an ensemble from `--seeds` as `model.json` with one `seed<N>/` folder per model), and its feature model in `<name>-features_<date>/` as `feature_model.joblib`, each with `training_config.json` and `metrics.json`. CNN runs appear under **Trained run** on MycoMorph's Classify page, and the tuned threshold Classify can offer is the one in `training_config.json`. `~/.modelprep/` also holds ModelPrep's settings, learning curves, and a cache of model scores. The folder keeps its name from when ModelPrep was a separate app, so runs trained then are still listed.

### ModelPrep on the command line

`modelprep-cli` does the same from a terminal; each command takes `--help`.

| Command | Purpose |
| --- | --- |
| `modelprep-cli info --h5 <all_crops.h5>` | Describe an HDF5 file: cells, channels, schema, metadata |
| `modelprep-cli models` | List the bundled classifier presets and whether their weights are downloaded; `--download` fetches missing ones |
| `modelprep-cli verify-model` | Check that a `.pth` or model `.json` loads and runs |
| `modelprep-cli doctor` | Report versions, the compute device, and the presets |
| `modelprep-cli label` | Open the interactive labeller |
| `modelprep-cli review` | Review and correct a model's predictions |
| `modelprep-cli train` | Train the CNN from labelled crops. `--architecture resnet18 --seeds 42,43,44` trains the way the 2026-11 presets were trained, and writes a `model.json` that averages the seeds |
| `modelprep-cli feature-model` | Train the feature-based classifier |
| `modelprep-cli evaluate` | Score a saved model on the current hold-out set |
| `modelprep-cli learning-curve` | Train on growing subsets of the labels and score each on the hold-out set |
| `modelprep-cli consistency` | Summarise the saved label-consistency checks |
| `modelprep-cli export` | Copy a trained CNN to a folder for MycoMorph's custom-model picker |

## Analysis and the morphology library

The **morphology library** collects per-cell features and crops from many runs so that experiments can be compared. It lives at `~/.mycomorph/morphology_library/`, and you can change the folder in the app. Older `~/.mycoprep/` or `feature_library` locations are moved there automatically.

- To add a run, tick library registration on the Features page, or use `mycomorph-cli library add`.
- The library stores a copy of each run's features, but only a *path* to its `all_crops.h5`. Moving a run folder breaks anything that reads its crops. `scripts/relink_library.py` repairs the paths.
- **Morphology Library Browser** (opened from the Features and Analysis pages) lists the registered runs. You can filter, import, edit, and remove them there.

The **Analysis** page plots a UMAP of per-condition profiles. Profiles are built from the per-cell features and summarised either as means or by optimal-transport distance. On this page you can:

- colour points by cluster, run, condition, reporter, replica, pathway, or any feature;
- choose a pooled or per-run baseline;
- apply Harmony batch correction (requires the `profiling` extra);
- merge replicates;
- highlight genes and compare them in a heatmap;
- export ranked matches and permutation tests as CSV, or open the plot in a browser.

## Command line

| Command | Purpose |
| --- | --- |
| `mycomorph` | Launch the GUI (same as `python -m mycomorph`); `mycomorph --modelprep` opens ModelPrep instead |
| `modelprep` | Launch ModelPrep (same as `python -m mycomorph.modelprep`) |
| `modelprep-cli …` | ModelPrep's labelling and training commands (see [ModelPrep on the command line](#modelprep-on-the-command-line)) |
| `mycomorph-cli split` | Split a multi-position CZI plate into per-well TIFFs |
| `mycomorph-cli segment` | Run Cellpose-SAM segmentation on CZI or TIFF input |
| `mycomorph-cli library …` | Manage the morphology library: `list`, `summary`, `add`, `update`, `remove`, `precompute-ot-views`, `gene-template`, `compare-representations` |
| `mycomorph-cli focus …` | Same as `mycomorph-focus` |
| `mycomorph-focus process` | Pick best-focus slices from a CZI and write OME-TIFFs |
| `mycomorph-focus review` / `label` / `compare` | Sample scenes, label best slices by hand, and score the focus metrics against those labels |

Each command takes `--help`. `mycomorph-cli label`, `review`, and `train` have moved to ModelPrep: they now print the `modelprep-cli` command to use and exit. `mycomorph-focus process` defaults to whole-field focus with the `vollath_f4` metric. The GUI defaults to EDF with the ensemble metric. By default, `process` moves the source CZI into `raw/` when it succeeds; pass `--no-archive` to leave it in place.

`scripts/` holds maintenance tools for the morphology library, each run as `python scripts/<name>.py --help`:

- `relink_library.py`: rewrite crop paths after moving the library to another machine.
- `drop_model.py` and `inspect_embeddings.py`: maintain the CNN embedding models (see [Hidden: CNN embeddings](#hidden-cnn-embeddings)).

## Configuration

| Environment variable | Effect |
| --- | --- |
| `MYCOMORPH_FOCI_WORKERS` | Number of worker processes for batch foci detection |
| `MYCOMORPH_CROP_CACHE_BYTES` | RAM cache for crops during embedding training (default 12 GB) |
| `MYCOMORPH_EMBEDDINGS` | Set to `1` to show the hidden CNN embeddings stage, page and views (see [Hidden: CNN embeddings](#hidden-cnn-embeddings)) |
| `MYCOMORPH_OT_JOBS` | Parallel jobs for optimal-transport precompute |
| `MYCOMORPH_SMOKE_TEST` | Set to `1` to make the GUI (or ModelPrep, with `--modelprep`) quit shortly after opening and print which window opened (used by CI) |
| `MODELPREP_GUI_TESTS` | Set to `1` to run ModelPrep's GUI tests, which need an offscreen Qt (CI sets it) |

## Development

### Hidden: CNN embeddings

MycoMorph can also train a CNN (an autoencoder or a supervised-contrastive ResNet-18) on the Features crops and write a per-cell embedding, and the Analysis page can compare conditions on those embeddings. This is not part of the current release: the Embeddings page and stage, the **Train embeddings** input mode and the CNN views on the Analysis page are hidden unless the environment variable `MYCOMORPH_EMBEDDINGS=1` is set (`src/mycomorph/gui/features.py`). The code stays in `core/autoencoder/` and `gui/panels/embeddings_panel.py`, and `mycomorph-cli library` still accepts its embedding options.

```
src/mycomorph/
├── core/                 # library: no Qt imports
│   ├── api.py            # facade the GUI stages call
│   ├── focus/            # focus picking + mycomorph-focus CLI
│   ├── extract/          # per-cell features, crops, QC plots, OT analysis, morphology library
│   ├── foci/             # normalisation, crosstalk, foci detectors
│   ├── autoencoder/      # CNN embedding models and training (hidden in the app, see above)
│   ├── models/           # bundled classifier weights (package data)
│   └── provenance.py     # output signatures and software versions
├── gui/
│   ├── panels/           # one panel per sidebar page
│   ├── pipeline/         # stage adapters, runner, run context
│   ├── ui/               # design system (theme, tokens, sidebar), shared with ModelPrep
│   └── widgets/          # live preview, plate map, library browser, model inspector, …
└── modelprep/            # ModelPrep: labeller and trainer for the cell-quality classifier
    ├── core/             # HDF5 crops reader, labels store, trainers, modelprep-cli
    └── gui/              # ModelPrep's window and pages
assets/                   # app icon; Mtb classifier training artifacts
docs/modelprep/           # labelling rubric and ModelPrep's dry-lab protocols
packaging/                # PyInstaller spec, bundle licence notice, icon generator
constraints/              # pinned Python 3.12 stack for the desktop bundle
validation/               # one-off validation studies (e.g. Cellpose model comparison)
tests/                    # tests/modelprep/ holds ModelPrep's tests
```

MycoMorph merges the former **ImagingPipeline** (core library) and **ImagePipelineGUI** (frontend) projects and was previously named `mycoprep`. **ModelPrep** joined in 0.5.0, with its git history, under `src/mycomorph/modelprep/`, `tests/modelprep/`, and `docs/modelprep/`. [docs/modelprep/README.md](docs/modelprep/README.md) maps its old commit hashes to the new ones.

Run the same checks as CI:

```bash
ruff check src tests
QT_QPA_PLATFORM=offscreen MODELPREP_GUI_TESTS=1 pytest -q
```

The tests need no GPU or microscopy data, because Cellpose is replaced with a fake, and they write ModelPrep's settings and models to a temporary home folder, never your own. On headless Linux, PyQt6 needs the system libraries listed in [.github/workflows/ci.yml](.github/workflows/ci.yml).

CI runs on Ubuntu and macOS with Python 3.10, 3.11, and 3.12; the 3.12 jobs install the pinned release stack. Pull requests also build the Windows bundle and the macOS app and smoke-launch each one as MycoMorph and as ModelPrep.

## Building a desktop bundle

The bundle config is in [packaging/mycomorph.spec](packaging/mycomorph.spec). Release builds use Python 3.12 and the pinned stack in [constraints/release-py312.txt](constraints/release-py312.txt). PyInstaller does **not** cross-compile, so build on the OS you intend to ship to.

One bundle holds both apps: the executable opens MycoMorph, and with `--modelprep` it opens ModelPrep. Each bundle also carries [packaging/BUNDLE_LICENSE.txt](packaging/BUNDLE_LICENSE.txt), `LICENSE`, and the PyQt6 and Qt licence texts (see [License](#license)). The app icons are generated from the SVG logos by `python packaging/make_icons.py`.

### Windows (`.exe`)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -c constraints\release-py312.txt -e . pyinstaller==6.16.0
pyinstaller packaging\mycomorph.spec
```

This produces `dist\MycoMorph\`, which contains `MycoMorph.exe` plus its DLLs and data. Zip the **whole folder** to distribute it.

### macOS / Linux

```bash
pip install -c constraints/release-py312.txt -e . pyinstaller==6.16.0
pyinstaller packaging/mycomorph.spec
```

On macOS this produces `dist/MycoMorph.app`; zip it with `ditto -c -k --keepParent dist/MycoMorph.app MycoMorph-macos.zip` so the app's symlinks survive. The app is not signed or notarised. On Linux it produces `dist/MycoMorph/`; on a machine without a display, set `QT_QPA_PLATFORM=offscreen` while building. A bundle runs only on the OS family (and, on macOS, the processor type) it was built on.

### Building Windows from a non-Windows host

PyInstaller can't cross-compile. Use one of:

- **GitHub Actions** with `runs-on: windows-latest`. This is how releases are built (see below).
- A Windows VM (Parallels, UTM, VMware).
- A spare Windows machine.

## Releases

Pre-built Windows bundles and macOS apps (Apple silicon) are published on the [Releases](https://github.com/timdewet/MycoMorph/releases) page. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

### Cutting a new release

Releases are driven by [release-please](https://github.com/googleapis/release-please-action) and [Conventional Commits](https://www.conventionalcommits.org/). You don't bump versions, tag, or run PyInstaller by hand.

1. Merge PRs into `main` with conventional-commit messages (see below).
2. release-please opens a single "chore(main): release mycomorph X.Y.Z" PR and keeps it up to date. The PR bumps the version in `src/mycomorph/__init__.py` and `pyproject.toml` and writes a CHANGELOG entry.
3. When you're ready to ship, merge that PR. release-please tags the commit and creates a GitHub Release with the changelog as its body.
4. A Windows runner and a macOS runner each build the bundle, check that the tag matches `__version__`, and upload `MycoMorph-windows.zip` and `MycoMorph-macos.zip` to the release.
5. Installed copies of the app show the update banner on their next launch.

**Conventional-commit prefixes that drive version bumps:**

| Prefix | Meaning | Bump |
| --- | --- | --- |
| `feat: …` | new user-facing feature | minor |
| `fix: …` | bug fix | patch |
| `feat!: …` or `BREAKING CHANGE:` in the footer | breaking API/UX change | major (minor while below 1.0) |
| `chore: …`, `docs: …`, `refactor: …`, `test: …`, `style: …`, `ci: …` | maintenance | none |

A PR with no `feat:` or `fix:` commits doesn't trigger a release, so refactors and README changes ship with the next real release. While the version is below 1.0, a breaking change (`feat!:` or `BREAKING CHANGE:`) bumps the minor version and is listed under breaking changes in the changelog, because [release-please-config.json](release-please-config.json) sets `bump-minor-pre-major`. Moving to 1.0.0 is a deliberate step: add `Release-As: 1.0.0` to a commit's footer.

**Manual rebuild:** if a build fails for a transient reason, re-run the failed job from the GitHub Actions UI. The release already exists; the re-run only rebuilds and re-uploads that platform's zip.

## Acknowledgments

MycoMorph uses methods from previously published research:

- **Cellpose-SAM** (Pachitariu, Rariden & Stringer, *bioRxiv* 2025) for cell segmentation.
- **MicrobeJ** (Ducret et al., *Nat. Microbiol.* 2016), **Oufti** (Paintdakhi et al., *Mol. Microbiol.* 2016), and **PSICIC** (Guberman et al., *PLoS Comput. Biol.* 2008) for the sub-pixel contour, medial-axis, and gradient-snap midline methods.
- **MOMIA** ([jzrolling/MOMIA](https://github.com/jzrolling/MOMIA), MIT licence) as inspiration for the midline-derived per-cell morphology columns.
- For foci detection and normalisation:
  - the à trous wavelet detector (Olivo-Marin, *Pattern Recognit.* 2002);
  - radial-symmetry localisation (Parthasarathy, *Nat. Methods* 2012);
  - h-maxima detection (Smal et al., *IEEE Trans. Med. Imaging* 2010);
  - the bacteroidal detector benchmarked by Wang et al. (*Biophys. J.* 2015);
  - Crocker–Grier centroid detection via trackpy;
  - BM3D (Dabov et al. 2007);
  - BaSiC (Peng et al. 2017).
- **Harmony** (Korsunsky et al., *Nat. Methods* 2019) for batch correction, via harmonypy.

Our implementations are written from scratch on top of scikit-image and SciPy; no upstream code is vendored. Each module cites its sources in its docstrings (e.g. `src/mycomorph/core/extract/_midline.py`, `src/mycomorph/core/foci/detectors/`). Credit for the underlying methods belongs to their original authors.

## License

MycoMorph's source code, including ModelPrep, is MIT-licensed. See [LICENSE](LICENSE).

The desktop bundles also contain PyQt6 (GPL v3) and Qt (LGPL v3), so each bundle as a whole is distributed under the GNU GPL v3. [packaging/BUNDLE_LICENSE.txt](packaging/BUNDLE_LICENSE.txt) says so. It ships in every bundle with the licence texts, and on Windows sits next to `MycoMorph.exe`.
