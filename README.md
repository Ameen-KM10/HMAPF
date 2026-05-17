# HMAPF — Dataset setup and configuration

This README explains how to provide the required datasets and how to edit runtime parameters for the `HMAPF_IP.ipynb` notebook.

## Files the notebook expects

- `Chikusei_imdb_128.pickle` (source domain) — a pickled imdb used by the Chikusei loader.
- Indian Pines target files (one of these name variants):
  - `indian_pines_corrected.mat` or `Indian_pines_corrected.mat` (data)
  - `indian_pines_gt.mat` or `Indian_pines_gt.mat` (ground truth labels)

## Where to place the files

The notebook searches a small list of candidate paths when loading datasets. Two common workflows are described below.

### A — Google Colab (upload to Google Drive)

1. Upload the dataset files to your Google Drive. Recommended locations:
   - `/MyDrive/datasets/Chikusei_imdb_128.pickle`
   - `/MyDrive/datasets/IP/indian_pines_corrected.mat`
   - `/MyDrive/datasets/IP/indian_pines_gt.mat`

2. In Colab, mount Drive (the notebook already includes this cell):

```python
from google.colab import drive
drive.mount('/content/drive')
```

3. The notebook will automatically search common Drive paths such as `/content/drive/MyDrive/datasets` and `/content/drive/My Drive/datasets`.

4. If you prefer to set the exact path manually, edit the source-loading cell near "Load Source Domain Data (Chikusei)" and set `dataset_base` to your Drive path, for example:

```python
dataset_base = '/content/drive/MyDrive/datasets'
with open(os.path.join(dataset_base, 'Chikusei_imdb_128.pickle'), 'rb') as handle:
    source_imdb = pickle.load(handle)
```

For Indian Pines you can also set explicit paths before the loader runs:

```python
test_data_path  = '/content/drive/MyDrive/datasets/IP/Indian_pines_corrected.mat'
test_label_path = '/content/drive/MyDrive/datasets/IP/Indian_pines_gt.mat'
```

### B — Running locally (on your machine)

1. Create the directories in the project root and copy the files there:
   - `./datasets/Chikusei_imdb_128.pickle`
   - `./datasets/IP/indian_pines_corrected.mat`
   - `./datasets/IP/indian_pines_gt.mat`

2. The notebook searches these candidate locations (so one of them must exist):

- For Chikusei: `../datasets`, `datasets` (project relative)
- For Indian Pines: `../datasets/IP`, `datasets/IP` (project relative)

3. Alternatively set absolute paths in the notebook cells (same snippets shown above).

## Install dependencies

Create a virtual environment and install the requirements file provided in the repo:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If you plan to use GPU acceleration, install a CUDA-compatible `torch` build matching your CUDA version (see PyTorch installation instructions) instead of the plain `torch` line in `requirements.txt`.

## Key parameters and where to edit them

Open the `HMAPF_IP.ipynb` notebook and find the `Config` class near the top (search for `class Config:`). Important fields:

- `feature_dim` : Output embedding dimensionality (default 120).
- `src_input_dim` : Number of source bands (Chikusei, default 128).
- `tar_input_dim` : Number of target bands (Indian Pines, default 220 for raw, 200 corrected).
- `n_dim` : Internal mapping dimensionality used by mappings (default 100).
- `class_num` : Number of classes used for training on source domain.
- `shot_num_per_class` : Support (shot) examples per class during meta-training.
- `query_num_per_class` : Query examples per class during meta-training.
- `episode` : Number of training episodes (default 3000).
- `test_episode` : Number of test episodes.
- `learning_rate` : Base learning rate for Adam optimizers.
- `test_class_num` : Number of classes used during testing (default 16).
- `test_lsample_num_per_class` : Labeled samples per class for the final test (3, 5 or 7 typically).
- `device` : Execution device string. Values: 'cuda', 'cpu', 'mps', or 'auto'.

To change a value, edit it directly in the `Config` class (the notebook sets `args = Config()` afterwards). Example — change to CPU only:

```python
class Config:
    ...
    device = 'cpu'

args = Config()
```

After editing, re-run the notebook cells that define `Config` and the device selection block.

## Where outputs are saved

- Models and per-run CSVs: `checkpoints/{dataset_name}/`
- Classification maps: `classificationMap/{dataset_name}/`

`dataset_name` is set in the notebook (`dataset_name = 'IP'` by default).

## How to run

- In Colab: open the notebook in Colab, mount Drive, confirm dataset paths, then run the cells sequentially.
- Locally: start Jupyter in the project folder and run `HMAPF_IP.ipynb`:

```bash
jupyter notebook HMAPF_IP.ipynb
```

The notebook calls `train_and_evaluate()` in the final cell — running that cell starts training.

## Troubleshooting

- If you see `FileNotFoundError` complaining about missing dataset files, verify the exact filenames and the paths described above.
- If you use GPU but `torch` can't find CUDA, either install the correct `torch` build or set `device = 'cpu'`.

## Notes

- This README only documents dataset placement and parameter editing. See the notebook cells themselves for model details and training logging.
