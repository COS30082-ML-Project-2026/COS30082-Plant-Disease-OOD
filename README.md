# Out-of-Distribution Plant Disease Identification

COS30082 Applied Machine Learning group project. The task is to identify crop–disease combinations that were absent from training. DPD-Small contains 8,000 training images, 2,000 seen test images, and 1,448 unseen test images. The full official evaluation ranks 333 candidate pairs: 323 observed in training and 10 unseen combinations.

## Project notebooks

| Component | Entry point |
| --- | --- |
| Baseline 1 — independent DINOv2 classifiers | [baseline1_independent.ipynb](baselines/baseline1_independent.ipynb) |
| Baseline 2 — shared DINOv2 backbone | [baseline2_multitask.ipynb](baselines/baseline2_multitask.ipynb) |
| Approach 1 — Supervised Contrastive Learning | [approach1_contrastive.ipynb](approaches/approach1_contrastive.ipynb) |
| Approach 2 — A5 Crop–Disease Feature Disentanglement | [Full Final A5 notebook](approach%202/approach2_Crop_Disease_Feature_Disentanglement.ipynb) |
| Approach 3 — Two-Head Pairwise Feature Fusion | [3Cv1 two-head notebook](approach3_best/approach3c_dino_pairwise_feature_fusion_two_head.ipynb) |
| Approach 4 — Two-Local–Global Disease Feature Learning | [approach_local_global_disease.ipynb](approaches/approach_local_global_disease.ipynb) |
| Shared data paths and evaluation code | [common/](common/) |
| Dataset downloader | [download_data.py](download_data.py) |
| Streamlit demo and retrieval index | [app.py](app.py), [build_index.py](build_index.py), [app_model.py](app_model.py) |

## 1. Set up the environment

Clone the repository and run the commands from its root. Use the shared `requirements.txt` for the notebooks and demo. For the Approach 2 full run, use **Python 3.13.17**, a CUDA-capable NVIDIA GPU and a driver compatible with the **CUDA 12.8 PyTorch build**. The reported Approach 2 run used PyTorch **2.9.1+cu128** on an **NVIDIA GeForce RTX 5090**. The Full Final notebook checks the Python version, the packages declared in [requirements.txt](requirements.txt), and CUDA availability.

Windows PowerShell, using an installed Python 3.13.17 interpreter:

```powershell
py -3.13 -c "import sys; assert sys.version_info[:3] == (3, 13, 17), sys.version"
```

After that succeeds, create the environment and install the repository dependencies:

```powershell
py -3.13 -m venv .venv
$projectPython = ".\.venv\Scripts\python.exe"
& $projectPython -m pip install --upgrade pip
& $projectPython -m pip install -r requirements.txt
& $projectPython -m pip check
& $projectPython -c "import sys, torch; print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

If the launcher selects a different patch release, use the path to your installed Python 3.13.17 executable for the version check and environment creation. For the full run, the last command should print `3.13.17 2.9.1+cu128 12.8 True`. If pip selected a different PyTorch build, install the CUDA 12.8 wheels into the same environment and repeat the check:

```powershell
& $projectPython -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1+cu128" "torchvision==0.24.1+cu128"
```

On Linux, use the installed Python 3.13.17 executable to create `.venv` and use `./.venv/bin/python` in place of `$projectPython`. The first dataset download and the first download of pretrained DINOv2 weights need internet access. In VS Code or Jupyter, select the interpreter in `.venv` as the notebook kernel.

## 2. Prepare DPD-Small

Download the dataset with the project downloader. [DPD-Small dataset](https://huggingface.co/datasets/print1Username/COS30082-Machine-Learning-Project.dataset)

```powershell
& $projectPython download_data.py
```

You can also place the original files in the following layout and skip the downloader. Image filenames in the CSVs are relative to `DPD_Small_dataset/`. Paths are defined in [common/config.py](common/config.py).

```text
data/
├── DPD_Small_train.csv
├── DPD_Small_test_seen.csv
├── DPD_Small_test_unseen.csv
└── DPD_Small_dataset/
    └── <image files>
```

## 3. Run the experiments

### Baseline 1 and Baseline 2

Open the baseline notebook from the repository root or `baselines/`. Use `DEBUG = False` and `RUN_TRAINING = True` for a full training run. Development ranks the 323 training-derived pairs. After model selection, run the separate final-evaluation section with `RUN_FINAL_EVALUATION = True`. Set `RUN_TRAINING = False` when reusing the matching saved checkpoint. Published baseline checkpoints and official exploratory results are available in the corresponding releases. [Baseline 1 release](https://github.com/COS30082-ML-Project-2026/COS30082-Plant-Disease-OOD/releases/tag/baseline1-dinov2-base-frozen-v1) · [Baseline 2 release](https://github.com/COS30082-ML-Project-2026/COS30082-Plant-Disease-OOD/releases/tag/baseline2-dinov2-base-frozen-v1)

### Approach 1 — Supervised Contrastive Learning

This approach trains a ResNet-50 with crop and disease heads and supervised contrastive losses for the two concepts.

1. Open [approach1_contrastive.ipynb](approaches/approach1_contrastive.ipynb) with the working directory set to `approaches/`.
2. Set `FULL_TRAINING = True` for the 20-epoch run. To reproduce the recorded scoring configuration, set `HP["seen_bias"] = 2.0` in Setup. The current notebook has `3.5`, while the committed result records `2.0`.
3. Run the cells in order. The notebook trains, evaluates and saves the model as `checkpoints/approach1_contrastive.pt`. The official figures for this recorded run use a seen-score penalty. [Saved results](results/approach1/approach1_contrastive.json)

### Approach 2 — Full Final A5

1. Open the [Full Final notebook](approach%202/approach2_Crop_Disease_Feature_Disentanglement.ipynb) in the full repository and select the Python 3.13.17 kernel.
2. Set `DEBUG = False` and choose **Run All**. Each run starts from public pretrained DINOv2 weights with fresh experiment heads. The notebook runs development, selection, full training-set refits and official evaluation in that order.
3. Set `DEBUG = True` for a one-epoch, training-only smoke test. Use the full-run setting to produce official metrics.

A5 separates crop and disease evidence with a global-token crop head and a patch-attention disease head. It adds the two scores to rank candidate pairs. The experiment compares the A5 Control, paired patch supervision, and staged unfreezing. Development holds out ten complete combinations from the training CSV, with five for tuning and five for an independent check. Model selection uses the **raw tune harmonic mean**. Checkpoints and calibration settings are locked before official evaluation.

### Approach 2 output files

A new notebook run writes to `results/approach2_a5_full_final/<run_id>/`. The published run is archived under [results/approach2_crop_disease_feature_disentanglement/20261127T113731797820Z](results/approach2_crop_disease_feature_disentanglement/20261127T113731797820Z).

| Location | What to look for |
| --- | --- |
| `development/` | `environment.json`, a copy of `requirements.txt`, `training_history.csv`, `selected_models.csv` and `raw_check_deltas.csv` |
| `final/` | `refit_history.csv` and `selection_lock.json` |
| `official/` | `official_raw_results.csv`, `official_calibrated_results.csv`, `matched_deltas.csv`, ranking diagnostics and confusion matrices |
| `checkpoints/approach2_a5_full_final/<run_id>/<model_id>/model.pt` | Full checkpoint for each selected or prespecified comparison model, relative to the repository root |

The development-selected checkpoint (`A5_Paired_Staged_e13`) is available as `model.pt` in the [Approach 2 GitHub Release](https://github.com/COS30082-ML-Project-2026/COS30082-Plant-Disease-OOD/releases/tag/Final_version_approach2).

### Approach 3 — Two-Head Pairwise Feature Fusion

This approach uses two DINOv2 towers, residual attention for feature fusion and two concept heads for pair scoring.

1. Open the [3Cv1 two-head notebook](approach3_best/approach3c_dino_pairwise_feature_fusion_two_head.ipynb). Set `DEBUG = False` to run the 20-epoch, four-block configuration.
2. Run Setup through Training with `RUN_FINAL_EVALUATION = False`. Training saves the validation-selected checkpoint and `selection.json` under `checkpoints/<run_name>/`.
3. After model selection is fixed, set `RUN_FINAL_EVALUATION = True` and run the Evaluation and Save sections in the same kernel. The generated official files go to `results/<run_name>/`. [Archived comparison](approach3_best/approach3c_dino_pairwise_feature_fusion_two_head_comparison.csv)

### Approach 4 — Two-Local–Global Disease Feature Learning

This approach uses a frozen shared DINOv2. The crop head reads the global token, and the disease head combines it with two learned local patch summaries.

1. Open [approach_local_global_disease.ipynb](approaches/approach_local_global_disease.ipynb) and run Setup and model definitions. The mode cell defaults to `MODE = "check"`, which checks the training split. Use `MODE = "validate"` to run pair-held-out validation.
2. Use `MODE = "full-train"` to fit the released configuration from scratch on all 8,000 training images for eight epochs. Alternatively, place the published `approach_local_global_disease_dinov2_two_local_full.pt` in `checkpoints/`.
3. With the full checkpoint in place, use `MODE = "final-evaluation"` and `SCORING = "raw"` for the equal-weight, zero-penalty result. The same checkpoint also supports `"weighted"` and `"calibrated"`. The release includes a separate result file for each scoring rule. [Two-Local–Global model and results release](https://github.com/COS30082-ML-Project-2026/COS30082-Plant-Disease-OOD/releases/tag/local-global-disease-dinov2-v1)

## 4. Reported results

The table reports official test results over 333 candidates. H is the harmonic mean of seen and unseen Top-1. The scoring column records whether a seen-pair penalty was applied.

| Model | Scoring | Seen Top-1 | Unseen Top-1 | H |
| --- | --- | ---: | ---: | ---: |
| Baseline 1 | Raw | 65.65% | 7.39% | 13.28% |
| Baseline 2 | Raw | 63.90% | 9.60% | 16.69% |
| Approach 1 — ResNet-50 + SupCon | Seen penalty 2 | 54.45% | 2.14% | 4.12% |
| Approach 2 — Crop–Disease Feature Disentanglement (A5 Control e02) | Raw | 62.45% | **15.54%** | 24.89% |
| Approach 3 — 3Cv1 two-head | Raw | 72.65% | 26.80% | 39.16% |
| Approach 4 — Two-Local–Global | Raw | 67.60% | 11.12% | 19.10% |

**Approach 2 checkpoint selection.** A5 Control e02 gave the highest official raw unseen Top-1 among the four A5 checkpoints in the prespecified comparisons. The development-selected A5 Paired Staged e13 checkpoint, available as `model.pt` in the Approach 2 release, scored 9.74% raw unseen Top-1 and 45.51% raw unseen Top-5. For all four A5 comparisons, including Top-5, see the [Approach 2 official raw results](results/approach2_crop_disease_feature_disentanglement/20261127T113731797820Z/official/official_raw_results.csv). Its supplementary calibration results are [recorded separately](results/approach2_crop_disease_feature_disentanglement/20261127T113731797820Z/official/official_calibrated_results.csv). The project treats official results as exploratory because earlier experiments had already inspected this test set.

## 5. Run the Streamlit demo

The current demo discovers its supported models through the `MODELS` registry in [app_model.py](app_model.py). It expects a compatible registered checkpoint at `checkpoints/baseline1_independent.pt` or `checkpoints/baseline2_multitask.pt`. Use the corresponding model name to build the training-image retrieval index before launching the app.

```powershell
# Example for an app-compatible Baseline 2 checkpoint
& $projectPython build_index.py baseline2_multitask
& $projectPython -m streamlit run app.py
```

The app displays the top five ranked pairs and the most similar training images. Keep the DPD-Small image directory available for retrieval. The current index builder uses the **323 training-derived pairs**. The official **333-candidate** evaluation runs in the experiment notebooks. The Full Final A5 checkpoints use their own nested paths and model format, and A5 is not registered in the current Streamlit app.

Machine-local datasets and model checkpoints are excluded from Git by the repository's ignore rules.
