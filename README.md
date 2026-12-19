<div align="center">

# 🛡️ Aegis

### Network Intrusion Detection with a Neural Network

**One connection in. One verdict out: normal, or intrusion.**

Arnab Das (19301029) · Avizit Sarkar (19201113) · BRAC University · CSE496

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22%2B-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.12%2B-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-GPLv3-blue?style=for-the-badge)](LICENSE)

[![Dataset](https://img.shields.io/badge/KDD%20Cup%201999-494%2C021%20rows-0E9594?style=for-the-badge)](https://kdd.ics.uci.edu/databases/kddcup99/kddcup.data_10_percent.gz)
[![Test accuracy](https://img.shields.io/badge/Test%20accuracy-0.9995-EE964B?style=for-the-badge)](#final-results)
[![Model size](https://img.shields.io/badge/Parameters-14%2C593-12355B?style=for-the-badge)](#model)

![LaTeX](https://img.shields.io/badge/Report%20%26%20slides-LaTeX-179B9A?style=for-the-badge&logo=latex&logoColor=white)

</div>

> A small neural network trained on the KDD Cup 1999 data. It reads a single
> network connection and says whether it looks normal or like an intrusion.
> Most of the work in this repo is not the network. It is the preprocessing,
> the split, and being careful about what the test set is allowed to touch.

---

## 📊 Results at a glance

<table>
<tr>
<td align="center" width="20%"><b><font color="#12355B">Accuracy</font></b><br><font size="6" color="#12355B"><b>0.9995</b></font><br><font color="#9AA5B1">held out test set</font></td>
<td align="center" width="20%"><b><font color="#12355B">Balanced acc.</font></b><br><font size="6" color="#12355B"><b>0.9994</b></font><br><font color="#9AA5B1">fair to the minority class</font></td>
<td align="center" width="20%"><b><font color="#0E9594">F1 score</font></b><br><font size="6" color="#0E9594"><b>0.9997</b></font><br><font color="#9AA5B1">precision and recall, together</font></td>
<td align="center" width="20%"><b><font color="#EE964B">ROC AUC</font></b><br><font size="6" color="#EE964B"><b>0.99999</b></font><br><font color="#9AA5B1">ranking quality</font></td>
<td align="center" width="20%"><b><font color="#E4572E">Intrusion share</font></b><br><font size="6" color="#E4572E"><b>80.3%</b></font><br><font color="#9AA5B1">what a constant model scores</font></td>
</tr>
</table>

Read the accuracy with the last box in mind. Intrusions are 80.3 percent of
this file, so a model that always answers "intrusion" already scores 0.803.
The balanced accuracy, precision and recall are the numbers that show the
model actually learned the normal class too. Full counts are in
[`results/metrics.json`](results/metrics.json), and the confusion matrix is
in the [report](docs/Aegis_Complete_Report.pdf).

### Confusion matrix on the test set

|  | Predicted normal | Predicted intrusion |
|---|---:|---:|
| **Actually normal** | 14,581 | 11 |
| **Actually intrusion** | 25 | 59,487 |

---

## 🗂️ The dataset in numbers

| | |
|---|---|
| Connections | **494,021** |
| Features per connection | **41** (38 numeric, 3 text) |
| Labels | **23**  -  normal plus 22 attack types |
| After collapsing attacks | **2**  -  normal vs intrusion |
| Smurf (largest attack) | 280,790 rows, 56.8% |
| Neptune | 107,201 rows, 21.7% |
| Normal traffic | 97,278 rows, 19.7% |
| Smallest attack (spy) | 2 rows |

Attack families, counted from the file itself:

| Family | Examples | Rows |
|---|---|---:|
| Normal | ordinary traffic | 97,278 |
| DoS | smurf, neptune, back, teardrop, pod, land | 391,458 |
| Probe | satan, ipsweep, portsweep, nmap | 4,107 |
| R2L | warezclient, guess\_passwd, spy, phf | 1,126 |
| U2R | buffer\_overflow, rootkit, loadmodule, perl | 52 |

Two of the 41 features (`num_outbound_cmds`, `is_host_login`) are zero on
every row. The preprocessor drops them. The smallest U2R class is worth a
second look: 52 rows in total means the model trains on about 36 of them, so
anything it claims about privilege escalation is mostly luck.

---

## ⚙️ How it works

```mermaid
flowchart LR
    A["Raw connections<br/>494,021 × 41"] --> B["Stratified split<br/>70 / 15 / 15"]
    B --> C["One-hot encode<br/>3 text fields, 80 columns"]
    C --> D["Standardise numeric<br/>fit on train only"]
    D --> E["PCA<br/>116 features to 32"]
    E --> F["Neural network<br/>128 · 64 · 32 · 1"]
    F --> G{"Normal or<br/>intrusion?"}
    G -->|probability ≥ 0.5| H["Intrusion"]
    G -->|probability < 0.5| I["Normal"]
```

**The split comes first.** The encoder, scaler and PCA are fitted on the
training rows only, the validation rows drive early stopping, and the test
rows stay locked away until the final evaluation. The first version of this
project fitted everything on the whole file and used the test set as its
validation data, which made the scores look better than they had earned.
Section 4.6 of the report lists every fault we found and fixed.

### Model

| Layer | Units | Activation | Parameters |
|---|---:|---|---:|
| Input (PCA components) | 32 | none | 0 |
| Hidden 1 | 128 | ReLU | 4,224 |
| Hidden 2 | 64 | ReLU | 8,256 |
| Hidden 3 | 32 | ReLU | 2,080 |
| Output | 1 | Sigmoid | 33 |
| **Total** | | | **14,593** |

Trained with Adam (learning rate 0.001), binary crossentropy, batch size 128,
balanced class weights, and early stopping with patience 5 on validation
loss. The network that shipped in the first notebook had a five unit softmax
layer in the middle. Softmax forces those units to sum to one, which throws
signal away on a binary task, so it is gone.

### Experiments we ran along the way

Holdout share sweep (earlier pipeline, kept in
[`results/split_sweep_legacy.csv`](results/split_sweep_legacy.csv)):

| Held out for testing | 15% | 25% | 35% | 45% | 55% | 65% | 75% | 85% | 95% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Test accuracy | 0.9912 | 0.9922 | **0.9937** | 0.9932 | 0.9917 | 0.9909 | 0.9903 | 0.9887 | 0.9893 |

Accuracy barely moved while the training set shrank from 85 percent of the
file to 5 percent. More rows were never the bottleneck.

PCA components sweep (earlier pipeline):

| Components | 3 | 6 | 10 | 12 | 16 | **32** | 38 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best accuracy | 0.9937 | 0.9938 | 0.9938 | 0.9941 | 0.9945 | **0.9991** | 0.9990 |

The jump between 16 and 32 is large next to every other step, and those runs
came from the pipeline with the leakage fault. We kept 32 components and
trust the rebuilt numbers at the top of this page more than this table.

---

## 🚀 Quick start

```bash
git clone https://github.com/thisisarnabdas/aegis.git
cd aegis
pip install -e ".[dev]"

# trains the model and writes results/metrics.json, results/model.keras
# and figures under docs/figures/
python -m aegis.train
```

The dataset downloads itself on the first run if it is not already in
`data/`. The original UCI link currently returns a 403 from some networks,
so the loader falls back to the scikit-learn figshare mirror of the same
file, and tells you exactly what to do if both fail.

Handy flags:

```bash
python -m aegis.train --max-rows 20000     # two minute smoke run
python -m aegis.train --components 16      # change the PCA width
python -m aegis.train --components 0       # turn PCA off entirely
python -m aegis.train --epochs 30 --batch-size 64
python -m pytest tests/ -q                 # smoke tests, no dataset needed
```

Prefer a notebook? [`main.ipynb`](main.ipynb) walks through the same
pipeline interactively.

---

## 📁 Repository map

| Path | What is in it |
|---|---|
| `src/aegis/data.py` | Loading, download mirrors, binary target, family counts |
| `src/aegis/preprocess.py` | Encoder, scaler, PCA pipeline, stratified split |
| `src/aegis/model.py` | Network definition, class weights, threshold predictions |
| `src/aegis/train.py` | Command line training run and metric reporting |
| `src/aegis/plots.py` | Training history, confusion matrix, label distribution |
| `main.ipynb` | Interactive walkthrough of the pipeline |
| `docs/report.tex` | Complete project report, source and compiled PDF |
| `docs/slides.tex` | Slide deck, source and compiled PDF |
| `results/metrics.json` | Config, split sizes and every reported metric |
| `results/split_sweep_legacy.csv` | Earlier holdout sweep, kept for the record |
| `tests/test_smoke.py` | Tests on synthetic data: split, encoding, threshold, shapes |
| `data/kddmodified.csv` | Early six column export. Kept for history, pipeline does not read it |

---

## 📄 Report and slides

Everything written for this project is LaTeX now. No slide files, no word
processor leftovers.

```bash
cd docs
pdflatex -jobname=Aegis_Complete_Report report.tex   # run twice so the contents page settles
pdflatex -jobname=Aegis_Slides slides.tex
```

- [`docs/Aegis_Complete_Report.pdf`](docs/Aegis_Complete_Report.pdf)  -  dataset, literature review, rebuilt method, results, the faults we fixed, limitations
- [`docs/Aegis_Slides.pdf`](docs/Aegis_Slides.pdf)  -  the presentation deck, including the background and literature review material

---

## ⚠️ Known limits

- KDD Cup 1999 traffic was simulated in 1998. Encrypted payloads and modern
  protocols are not in it, and 80 percent of rows being attacks is nowhere
  near a real network.
- Rare families cannot be learned from this file. U2R has 52 rows in total.
- The model returns a probability, not a reason. Explanations are future work.
- It scores connections from a file. Live traffic at line rate is a different
  engineering problem and is not claimed here.

Next steps we would actually take: NSL-KDD and CIC-IDS2017, per family
detection rates, an ensemble with a tree model, and a week on a live tap
counting false alarms per hour.

---

## 🤝 Authors

**Arnab Das**  -  19301029  -  arnab.das@g.bracu.ac.bd
**Avizit Sarkar**  -  19201113  -  avizit.sarkar@g.bracu.ac.bd

BRAC University, Department of Computer Science and Engineering.

Licensed under GPL-3.0. See [`LICENSE`](LICENSE). Built on the KDD Cup 1999
data from the UCI Machine Learning Repository.



