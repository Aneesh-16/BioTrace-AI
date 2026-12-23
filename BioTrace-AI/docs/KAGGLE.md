# Running on Kaggle

## Prepare once

1. **Repository:** upload `BioTrace-AI.zip` as a Kaggle dataset.
2. **Weights:** create a dataset with `BEATs_iter3_plus_AS2M.pt` (manual download, see `python -m scripts.download_weights`). Add `dinov2_vits14_pretrain.pth`
   and `md_v5a.0.1.pt` if you will train offline; with internet on they download themselves.
3. **Xeno-canto key:** *Add-ons → Secrets* → `XENO_CANTO_API_KEY`.

## Run

Train twice: first with `configs/kaggle.yaml` (BEATs + DINOv2, the baseline), then with `configs/kaggle_bio.yaml`
(BEATs + Perch v2 joined, BioCLIP 2 with zero-shot). In notebook 01 set `CONFIG`, or set `AUDIO_ENCODER` and `IMAGE_ENCODER`.
Embeddings are cached per encoder, so the second run reuses nothing it should not. Keep the bundle with the better validation
scores (`experiment_comparison.csv`). Then run `python -m scripts.multi_seed --config <winning config> --seeds 42 1 2` to report
averages over three sets of withheld species.


| Notebook | Accelerator | Internet | Attach | Produces |
|---|---|---|---|---|
| `00_collect_dataset` | none | on | repository | validated dataset; save the output as a dataset |
| `01_train_kaggle` | GPU T4 x2 | on or off | repository, validated dataset, weights | `outputs/biotrace_bundle.zip`, metrics, plots, model card |
| `02_inference_kaggle` | GPU or CPU | on or off | repository, bundle, weights, unseen files | `inference_results.csv` and `.json` |

Upload each notebook, attach the inputs, check the *Settings* cell, then *Run All*. In notebook 02 set `INPUT_DIR`.

**Offline:** on a computer with the same Python version and Linux platform, run
`pip download -d wheels timm librosa soundfile soxr torchaudio catboost hdbscan umap-learn megadetector`, and attach the `wheels` folder as a dataset.
`torchaudio` must match Kaggle's installed PyTorch version.

**Missing weights stop notebook 01.** Set `ALLOW_LIGHTWEIGHT = True` only if you accept handcrafted features; the active configuration is printed and saved.

**Session ended early?** Embeddings and training state are cached in `/kaggle/working`. Save that output, attach it and copy `embeddings/` back to
`/kaggle/working/embeddings` to continue.

**Time plan for 24 hours:** start notebook 00 first, because rate limits make it the slowest step. Meanwhile run `01` on the synthetic fixture
(`BIOTRACE_NOTEBOOK_CONFIG=configs/fixture.yaml`) to check the environment. Try fine-tuning only after the frozen pipeline has produced a bundle.

## Data from Hugging Face instead of a Kaggle input

If notebook 00's `datasets` folder (or a ZIP of it) is in a Hugging Face dataset repository, notebook 01 can download it
directly: set `HF_DATA_REPO = "your-name/your-repo"` in the Settings cell and turn Internet on. For a private repository,
add a read token under *Add-ons → Secrets* as `HF_TOKEN` and switch it on for the notebook. The data goes to
`/kaggle/tmp/biotrace_data`, outside `/kaggle/working`, so it is not copied into the notebook's saved output. Inside the
repository `manifests/` must stay beside `media/` and `cache/`, because media paths are relative to that folder.
