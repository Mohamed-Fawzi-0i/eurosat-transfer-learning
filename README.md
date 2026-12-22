# EuroSAT land-use classifier: transfer learning, end to end

A satellite image classifier that you can train, serve behind an API, run in Docker, and inspect
in a database. The point of the project is not the 94.96% accuracy. It is that you can explain every
step: why a pretrained model beats one trained from zero, why the last layer is replaced, why the
learning rate for the pretrained part is smaller, and how an image becomes a row in a table.

**Dataset:** EuroSAT, 10 classes of Sentinel-2 satellite patches, MIT licence.
**Model:** ResNet18 pretrained on ImageNet, fine-tuned on 4,500 images.
**Serving:** FastAPI + SQLite, containerised with Docker.

[العربية: اقرأ `README.ar.md`](README.ar.md) | [Colab notebook](notebooks/train_colab.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mohamed-Fawzi-0i/eurosat-transfer-learning/blob/main/notebooks/train_colab.ipynb)

---

## Results

All numbers below are from one real run of `python train.py` on a single CPU core
(no GPU), with the split and seed committed in `src/config.py`. Same data, same 4 epochs,
same augmentation in all three rows.

| Experiment | What trains | Test accuracy | Macro-F1 | Time |
|---|---|---|---|---|
| From scratch | SmallCNN (1.19M params), random weights | 72.40% | 0.7204 | 251 s |
| Feature extraction | Frozen ResNet18 + linear head (5k params) | 92.64% | 0.9263 | 53 s |
| Fine-tune | ResNet18, `layer4` + classifier | 94.96% | 0.9495 | 264 s |

![Validation accuracy while training](docs/figures/training_curves.png)

The frozen backbone, trained for a few seconds on cached features, already beats the CNN trained
from random weights. Fine-tuning the last block adds the rest. That gap is what transfer learning
buys you, measured rather than asserted.

![Confusion matrix](docs/figures/confusion_matrix.png)

![Sample predictions](docs/figures/sample_predictions.png)

The fine-tuned model's weakest class is **Highway** (recall 0.85): 9 of its 125 test patches were
predicted as River and 5 as AnnualCrop, which is the expected failure for a thin grey strip that
looks like a riverbank from above. SeaLake and Forest are the strongest (F1 0.98).

Per-class precision and recall for all three models: `artifacts/metrics.json` (written by every run).

---

## The idea, in one page

A convolutional network trained on ImageNet has learned, in its early layers, to detect edges and
colour blobs; in its middle layers, textures and simple shapes; in its late layers, object parts.
Almost none of that is specific to the 1000 ImageNet classes. It is generic "how to look at a
picture".

So instead of starting from random numbers:

1. Take the pretrained network.
2. Throw away its last layer, which outputs 1000 ImageNet classes.
3. Put a new layer there, with 10 outputs for our 10 land-use classes.
4. Train. Either only the new layer (feature extraction), or the new layer plus the last block
   (fine-tuning).

The pretrained part already knows how to see. We only teach it what to look *for*.

Three ways to do it, and this repo implements all three so you can compare:

| Mode | What is updated | When to use it |
|---|---|---|
| From scratch | everything, random init | lots of data, or no pretrained model exists for your domain |
| Feature extraction | only the new head | small dataset, fast baseline, limited compute |
| Fine-tuning | head + last block | small dataset, need the extra accuracy |

Failure modes worth knowing, all of them visible in this code:

- **Wrong normalisation.** The pretrained weights expect ImageNet mean and std. Feed it
  `[0, 1]` pixels and accuracy collapses. See `IMAGENET_MEAN` in `src/config.py`.
- **Learning rate too high during fine-tuning.** A big step on a pretrained block destroys what it
  learned (catastrophic forgetting). That is why `layer4` gets `1e-4` and the head gets `1e-3`.
- **Unfreezing everything on a small dataset.** 4,500 images cannot re-train 11M parameters.
  Overfitting follows within two epochs.

---

## How to run it

### 1. Train, without installing anything (recommended first step)

Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab
(`Runtime > Change runtime type > T4 GPU`, then `Run all`). It downloads the data, trains all
three experiments, plots the results and gives you `model.pt` to download.

The notebook is standalone: it does not need the rest of the repository.

### 2. Train locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python scripts/download_data.py            # ~95 MB, unpacks data/eurosat/<Class>/*.jpg
python train.py                            # writes artifacts/model.pt, artifacts/metrics.json, docs/figures/
```

On a CPU this takes roughly 9 minutes. On a Colab GPU it is a couple of minutes.

Useful flags: `--epochs-scratch`, `--epochs-finetune`, `--batch-size`, `--data-dir`, `--out-dir`.

### 3. Serve it

```bash
uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000> for an upload form, or:

```bash
curl -F "file=@some_patch.jpg" http://127.0.0.1:8000/predict
```

```json
{
  "id": 1,
  "prediction": {"label": "SeaLake", "label_ar": "بحر/بحيرة", "probability": 0.9812},
  "top3": [{"label": "SeaLake", "probability": 0.9812}, {"label": "River", "probability": 0.0114}, ...],
  "latency_ms": 41.3,
  "image_size": [64, 64]
}
```

Every request is inserted into SQLite, so you can look at what the service has actually done:

```bash
curl http://127.0.0.1:8000/predictions
sqlite3 predictions.db "SELECT predicted, COUNT(*) n, ROUND(AVG(confidence), 3) avg_conf FROM predictions GROUP BY 1 ORDER BY n DESC;"
```

| Endpoint | What it returns |
|---|---|
| `GET /health` | service status and how many predictions are logged |
| `GET /classes` | the 10 class names, English and Arabic |
| `POST /predict` | top-3 classes with probabilities, and the row id it wrote |
| `GET /predictions?limit=20` | the most recent rows from SQLite |

### 4. Run it in Docker

```bash
docker compose up --build      # needs artifacts/model.pt from step 1 or 2
curl http://127.0.0.1:8000/health
```

The image is CPU-only (`torch` from the PyTorch CPU index) so it stays around 1 GB instead of
several. The checkpoint is mounted from `./artifacts` and the database lives in `./db`, so both
survive a container restart.

### 5. Tests

```bash
pytest -q
```

The tests need `artifacts/model.pt`; without it they skip instead of failing.

---

## Repository layout

```
.
├── train.py                  # runs the 3 experiments, writes model.pt + metrics.json + figures
├── src/
│   ├── config.py             # class order, image size, normalisation, split sizes, seed
│   ├── data.py               # stratified split + transforms + Dataset
│   ├── model.py              # ResNet18 factory, freeze / unfreeze helpers, SmallCNN baseline
│   ├── train_utils.py        # train loop, evaluation, metrics (accuracy, macro-F1, per-class)
│   └── plots.py              # training curves, confusion matrix, prediction grid
├── app/
│   ├── main.py               # FastAPI: /predict, /predictions, /health, /classes, upload form
│   ├── model.py              # loads model.pt, applies the exact evaluation preprocessing
│   └── db.py                 # SQLite schema + insert + query
├── tests/test_api.py         # API tests (health, predict, logging, bad input)
├── notebooks/train_colab.ipynb  # the same pipeline, cell by cell, runnable on a free GPU
├── scripts/download_data.py  # downloads and unpacks EuroSAT
├── docs/figures/             # the three figures in this README
├── Dockerfile
└── docker-compose.yml
```

Two rules keep this honest:

- `src/config.py` is the only place that defines image size, class order and normalisation.
  Training and serving both import it, so the API cannot quietly disagree with the model.
- `artifacts/` and `data/` are git-ignored. Weights and datasets do not belong in a repository.

---

## How the code fits together

**`scripts/download_data.py`** downloads the zip and unpacks the 10 class folders. Nothing clever.

**`src/data.py`** builds the split: for each class, shuffle with a fixed seed, take 450 for
training, 125 for validation, 125 for test. Stratified, so every class is equally represented.
Training images get augmentation (random crop, horizontal and vertical flip). Vertical flip is
fine here because a satellite image has no "up". Validation and test images get only resize and
normalise, because you want to measure the model, not the dice roll.

**`src/model.py`** is where transfer learning actually happens:

```python
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, num_classes)   # 1000 classes -> 10
```

`freeze_all` sets `requires_grad = False` everywhere: the optimiser then has nothing to update in
the backbone. `unfreeze_last_block` re-enables `layer4` and the new head.

**`train.py`** runs the three experiments in order and prints one line per epoch, so you can watch
the from-scratch model crawl while the fine-tuned one jumps.

**`app/model.py`** rebuilds the same architecture with `pretrained=False` (no download at
runtime), loads the weights, and applies the evaluation transform from `src/data.py`.
If those two transforms ever diverge, predictions get worse in a way that is very hard to debug,
which is exactly why the constants are shared.

**`app/db.py`** is plain `sqlite3`: one table, one `INSERT` per request, and a `SELECT` for
`/predictions`. No ORM, so you can see the SQL.

---

## Dataset and licence

[EuroSAT](https://github.com/phelber/EuroSAT), 27,000 labelled Sentinel-2 patches, 10 classes,
64x64 pixels. Released by its authors under the MIT licence; the imagery comes from ESA's
Copernicus Sentinel-2 open data. This repository uses the RGB version, 700 images per class,
split as described above.

If you publish anything based on it, cite:

> Helber, P., Bischke, B., Dengel, A., Borth, D. (2019). EuroSAT: A Novel Dataset and Deep Learning
> Benchmark for Land Use and Land Cover Classification. *IEEE Journal of Selected Topics in Applied
> Earth Observations and Remote Sensing*.

Project code: MIT (see `LICENSE`).

---

## Limitations, and what I would do next

- **128px, not 224px.** EuroSAT images are 64x64; 224 would mean inventing 3.5x the pixels. 128 is
  a compromise that keeps CPU training feasible. A GPU run at 224 would probably add a point.
- **No hyperparameter search.** Learning rates and epoch counts were chosen from experience, not
  tuned. There is no evidence they are optimal.
- **CPU-only numbers.** The timings are one core, no GPU. Do not read them as a benchmark of the
  method.
- **SQLite, single process.** Fine for a demo, wrong for real traffic. Postgres and a queue would
  be the next step.
- **No authentication, no input size limit.** The API accepts any image and stores it nowhere,
  which is fine for a demo and unacceptable in production.
- **Next:** export to ONNX and compare inference speed, add a `/predict` batch endpoint, add
  Prometheus metrics, and train the same pipeline on a second dataset to show the recipe transfers.

---

## Interview questions this repo should let you answer

1. Why does a pretrained model beat a from-scratch one on 4,500 images?
2. What exactly is in `layer4` that is not in `layer1`, and why unfreeze the last block first?
3. Why replace `model.fc` instead of adding a layer after it?
4. Why two learning rates, and what happens if you give `layer4` a rate of `1e-2`?
5. Why is the normalisation in the API identical to the one in training?
6. What does `model.eval()` change, and what breaks if you forget it?
7. Where would this pipeline fail on a different dataset (medical, night photos, documents)?
8. How would you know the model is wrong in production, given only the SQLite log?
