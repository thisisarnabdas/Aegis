<div align="center">

# 🛡️ Aegis

### Network Intrusion Detection with a Neural Network

**One connection in. One verdict out: normal or intrusion.**

Arnab Das (19301029) · Avizit Sarkar (19201113) · BRAC University · CSE496

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22%2B-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.12%2B-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-GPLv3-blue?style=for-the-badge)](LICENSE)

[![Dataset](https://img.shields.io/badge/KDD%20Cup%201999-494%2C021%20rows-0E9594?style=for-the-badge)](https://kdd.ics.uci.edu/databases/kddcup99/kddcup.data_10_percent.gz)
[![Test accuracy](https://img.shields.io/badge/Test%20accuracy-99.96%25-EE964B?style=for-the-badge)](#-results-at-a-glance)
[![Mistakes](https://img.shields.io/badge/Test%20mistakes-32%20of%2074%2C104-E4572E?style=for-the-badge)](#-a-few-things-we-found-interesting)
[![Model size](https://img.shields.io/badge/Parameters-14%2C593-12355B?style=for-the-badge)](#model)

![LaTeX](https://img.shields.io/badge/Report%20%26%20slides-LaTeX-179B9A?style=for-the-badge&logo=latex&logoColor=white)

</div>

Aegis is a small neural network we built for our CSE496 project at BRAC
University. It reads one connection from the KDD Cup 1999 dataset and decides
whether it looks like ordinary traffic or an intrusion. The network itself is
tiny: 14,593 parameters, three hidden layers, and about two minutes of training
on a laptop. Most of the work went into preprocessing, the train/validation/test
split, and making sure the test rows never influenced anything before the final
evaluation.

In our first version we fitted the scaler and PCA on the whole file and used
the test set for early stopping. The scores looked great, which was the problem.
This repo is the rebuilt version, and the report lists every mistake we found
along the way.

---

## 📊 Results at a glance

<table>
<tr>
<td align="center" width="20%"><b><font color="#12355B">Accuracy</font></b><br><font size="6" color="#12355B"><b>0.9996</b></font><br><font color="#9AA5B1">held out test set</font></td>
<td align="center" width="20%"><b><font color="#12355B">Balanced acc.</font></b><br><font size="6" color="#12355B"><b>0.9995</b></font><br><font color="#9AA5B1">fair to the minority class</font></td>
<td align="center" width="20%"><b><font color="#0E9594">F1 score</font></b><br><font size="6" color="#0E9594"><b>0.9997</b></font><br><font color="#9AA5B1">precision and recall together</font></td>
<td align="center" width="20%"><b><font color="#EE964B">ROC AUC</font></b><br><font size="6" color="#EE964B"><b>0.99996</b></font><br><font color="#9AA5B1">ranking quality</font></td>
<td align="center" width="20%"><b><font color="#E4572E">Intrusion share</font></b><br><font size="6" color="#E4572E"><b>80.3%</b></font><br><font color="#9AA5B1">what a constant model scores</font></td>
</tr>
</table>

The accuracy is 0.9996 on 74,104 held-out test rows, which works out to 32
mistakes. That number needs some context. About 80.3% of the dataset is
attacks, so a model that always answers "intrusion" already scores 0.803.
Balanced accuracy, precision, recall and the confusion matrix are the numbers
that tell us whether Aegis actually learned normal traffic too. Full counts are
in [`results/metrics.json`](results/metrics.json), and the full write-up is in
the [report](docs/Aegis_Complete_Report.pdf).

### 🧮 Confusion matrix on the test set

|  | Predicted normal | Predicted intrusion |
|---|---:|---:|
| **Actually normal** | 14,582 | 10 |
| **Actually intrusion** | 22 | 59,490 |

Out of 74,104 test connections, 32 were classified wrongly. Ten normal
connections triggered a false alarm, and 22 intrusions slipped through.

---

## 🎨 Visual results

Here are the charts from the final run. The notebook writes all of them into
[`docs/figures/`](docs/figures/) as both PNG and vector PDF.

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/figures/training_history.png" alt="Training and validation loss and accuracy curves" width="100%">
<br><sub><b>Training history.</b> Loss and accuracy over 24 epochs. Early stopping halted training once validation loss stopped improving.</sub>
</td>
<td width="50%" valign="top">
<img src="docs/figures/confusion_matrix.png" alt="Confusion matrix on the test set" width="100%">
<br><sub><b>Confusion matrix.</b> 14,582 normal connections were called correctly and 59,490 intrusions were caught. Only 32 mistakes in total.</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/figures/attack_families.png" alt="Donut chart of attack families and normal traffic" width="100%">
<br><sub><b>Where the connections come from.</b> DoS attacks are 79.24% of the file, normal traffic is 19.69%, and U2R is only 52 rows (0.01%).</sub>
</td>
<td width="50%" valign="top">
<img src="docs/figures/family_detection.png" alt="Correct verdict rate by traffic family on the test set" width="100%">
<br><sub><b>Accuracy by family.</b> DoS and Probe are close to perfect, R2L is 92.97%, and U2R is 8 out of 10 test rows. That U2R bar comes with a small-sample warning.</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/figures/confidence_histogram.png" alt="Histogram of predicted intrusion probabilities for normal and intrusive connections" width="100%">
<br><sub><b>Model confidence.</b> Normal and intrusive connections land at opposite ends of the probability scale. Only 10 false alarms and 22 misses sit near the middle.</sub>
</td>
<td width="50%" valign="top">
<img src="docs/figures/threshold_tradeoff.png" alt="False alarms versus missed intrusions across decision thresholds" width="100%">
<br><sub><b>Choosing a threshold.</b> Lower thresholds catch more attacks but raise false alarms. Higher thresholds do the reverse. At 0.5 we get 10 false alarms and 22 missed intrusions.</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/figures/pca_variance.png" alt="Cumulative and per-component explained variance for PCA" width="100%">
<br><sub><b>PCA variance.</b> The first 32 components keep 99.8% of the variance in the 116 encoded features.</sub>
</td>
<td width="50%" valign="top">
<img src="docs/figures/label_distribution.png" alt="Bar chart of the most common dataset labels" width="100%">
<br><sub><b>Most common labels.</b> Smurf and Neptune dwarf everything else, which is why raw accuracy needs context.</sub>
</td>
</tr>
</table>

---

## 🎯 A few things we found interesting

- 🪄 **32 mistakes on 74,104 test connections.** That is 99.957% accuracy, with the test set untouched until the last step.
- 🚨 **Normal traffic false alarm rate: 0.069%.** Only 10 of the 14,592 normal test connections were flagged as intrusions.
- 🧠 **32 PCA components keep 99.8% of the variance.** The 116 encoded features go in, 32 components come out, and very little signal is lost.
- 🐜 **The model is small.** 14,593 parameters across layers of 128 → 64 → 32 → 1, about 57 KB of weights, and around two minutes of CPU training.
- 👑 **Smurf is the biggest group by far.** It has 280,790 rows, or 56.8% of the whole file. All DoS attacks together are 79.24%.
- 💜 **U2R is a reminder of the data's limits.** We caught 8 of 10 U2R test rows, but there are only 52 U2R rows in the entire file. A different split could easily move that number.
- 🎚️ **Thresholds change the error mix.** At 0.05 we get 24 false alarms and 10 misses. At 0.5 it is 10 and 22. At 0.95 it becomes 5 false alarms and 83 misses.
- 🧮 **Always guessing "intrusion" gets 80.3% accuracy.** Our balanced accuracy is 0.9995, which is a better sign that the model actually learned normal traffic.

---

## 🗂️ The dataset in numbers

| | |
|---|---:|
| Connections | **494,021** |
| Features per connection | **41** (38 numeric, 3 text) |
| Labels | **23**: normal plus 22 attack types |
| After collapsing attacks | **2**: normal vs intrusion |
| Smurf (largest attack) | 280,790 rows, 56.8% |
| Neptune | 107,201 rows, 21.7% |
| Normal traffic | 97,278 rows, 19.7% |
| Smallest attack (spy) | 2 rows |

Attack families, counted from the file itself:

| Family | Examples | Rows | Share |
|---|---|---:|---:|
| Normal | ordinary traffic | 97,278 | 19.69% |
| DoS | smurf, neptune, back, teardrop, pod, land | 391,458 | 79.24% |
| Probe | satan, ipsweep, portsweep, nmap | 4,107 | 0.83% |
| R2L | warezclient, guess\_passwd, spy, phf | 1,126 | 0.23% |
| U2R | buffer\_overflow, rootkit, loadmodule, perl | 52 | 0.01% |

Two of the 41 features (`num_outbound_cmds`, `is_host_login`) are zero on
every row, so the preprocessor drops them. The U2R family is worth a closer
look: 52 rows in total means the training split sees around 36 of them. Any
claim the model makes about privilege escalation is mostly luck.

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

We split the data before fitting anything. The encoder, scaler and PCA only
see the training rows. Early stopping watches validation loss, and the test rows
stay locked away until the final evaluation. The first version of this project
did the opposite, which is why its numbers looked a little too good. Section
4.6 of the report has the full list of problems we found and fixed.

### Model

| Layer | Units | Activation | Parameters |
|---|---:|---|---:|
| Input (PCA components) | 32 | none | 0 |
| Hidden 1 | 128 | ReLU | 4,224 |
| Hidden 2 | 64 | ReLU | 8,256 |
| Hidden 3 | 32 | ReLU | 2,080 |
| Output | 1 | Sigmoid | 33 |
| **Total** | | | **14,593** |

Training uses Adam with a learning rate of 0.001, binary crossentropy, batch
size 128, balanced class weights, and early stopping with patience 5 on
validation loss. The first notebook had a five-unit softmax layer between the
hidden layers and the output. Softmax forces its units to sum to one, which
wastes information on a binary task, so we removed it.

### Experiments we ran along the way

Holdout share sweep from the earlier pipeline, kept in
[`results/split_sweep_legacy.csv`](results/split_sweep_legacy.csv):

| Held out for testing | 15% | 25% | 35% | 45% | 55% | 65% | 75% | 85% | 95% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Test accuracy | 0.9912 | 0.9922 | **0.9937** | 0.9932 | 0.9917 | 0.9909 | 0.9903 | 0.9887 | 0.9893 |

Accuracy hardly moved even when the training set shrank from 85% of the file
to 5%. Adding more rows was not the bottleneck.

PCA component sweep from the earlier pipeline:

| Components | 3 | 6 | 10 | 12 | 16 | **32** | 38 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best accuracy | 0.9937 | 0.9938 | 0.9938 | 0.9941 | 0.9945 | **0.9991** | 0.9990 |

The jump from 16 to 32 components is much larger than every other step in that
table, and those runs came from the pipeline with the leakage problem. We kept
32 components, but we trust the rebuilt numbers at the top of this page more
than the sweep results.

---

## 🚀 Quick start

```bash
git clone https://github.com/thisisarnabdas/aegis.git
cd aegis
pip install -r requirements.txt

# open main.ipynb in JupyterLab, VS Code, or Google Colab and run all cells
jupyter lab main.ipynb
```

The whole project lives in [`main.ipynb`](main.ipynb): data loading, split,
preprocessing, model, training, evaluation, charts, and saving
`results/metrics.json` and `results/model.keras`. A full run takes about two
minutes on a typical laptop. The notebook downloads the dataset on first run
if it is not already in `data/`. The original UCI link sometimes returns a 403,
so the loader tries the scikit-learn figshare mirror next and prints a clear
message if both fail.

The seeds for the split, PCA and model are fixed, so rerunning the notebook
in the same environment reproduces the same split and the same numbers. To try a smaller run or change
the PCA width, edit the settings cell at the top of the notebook:

```python
SEED = 42
N_COMPONENTS = 32          # set to 0 to turn PCA off
EPOCHS = 50
BATCH_SIZE = 128
MAX_ROWS = None            # set to 20000 for a quick smoke run
```

---

## 📁 Repository map

| Path | What is in it |
|---|---|
| `main.ipynb` | The whole pipeline: data loading, split, preprocessing, model, training, evaluation, charts, and saving results |
| `requirements.txt` | Python dependencies for running the notebook |
| `docs/figures/` | Every chart as PNG for the web and PDF for LaTeX |
| `docs/report.tex` | Complete project report, source and compiled PDF |
| `docs/slides.tex` | Slide deck, source and compiled PDF |
| `results/metrics.json` | Config, split sizes, family detection, PCA variance and every reported metric |
| `results/model.keras` | Trained Keras model saved by the notebook |
| `results/split_sweep_legacy.csv` | Earlier holdout sweep, kept for the record |
| `data/kddmodified.csv` | Early six column export. Kept for history, not read by the pipeline |

---

## 📄 Report and slides

All of our written work is in LaTeX. The compiled PDFs are in `docs/`.

```bash
cd docs
pdflatex -jobname=Aegis_Complete_Report report.tex   # run twice so the contents page settles
pdflatex -jobname=Aegis_Slides slides.tex
```

- [`docs/Aegis_Complete_Report.pdf`](docs/Aegis_Complete_Report.pdf): dataset, literature review, rebuilt method, results, visual tour, the faults we fixed, and limitations
- [`docs/Aegis_Slides.pdf`](docs/Aegis_Slides.pdf): presentation deck with background and literature review material

---

## ⚠️ Known limits

- KDD Cup 1999 traffic was simulated in 1998. Encrypted payloads and modern protocols are not in it, and having 80% attacks is nowhere near a real network.
- Rare families cannot really be learned from this file. U2R has 52 rows in total, and our 80% test score there is 8 out of 10 rows.
- The model outputs a probability, not an explanation. That is still future work.
- It scores connections from a file. Live traffic at line rate is a different engineering problem, and we do not claim to solve it here.

If we keep working on this, we would like to try NSL-KDD and CIC-IDS2017, report
per-family detection rates, test an ensemble with a tree model, and spend a week
on a live tap counting false alarms per hour.

---

## 🤝 Authors

**Arnab Das** (19301029) · arnab.das@g.bracu.ac.bd

**Avizit Sarkar** (19201113) · avizit.sarkar@g.bracu.ac.bd

BRAC University, Department of Computer Science and Engineering.

Licensed under GPL-3.0. See [`LICENSE`](LICENSE). Built on the KDD Cup 1999
data from the UCI Machine Learning Repository.

<div align="center">

**One connection in. One verdict out.** 🛡️

</div>
