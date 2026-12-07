# Outlier Detection

![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![NumPy](https://img.shields.io/badge/numpy-1.26-013243)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E)
![matplotlib](https://img.shields.io/badge/matplotlib-3.10-11557C)

A simple **density-based outlier detection algorithm** for N-dimensional data, compared side by side with three scikit-learn detectors.

For every column, the algorithm builds a window around each point and counts how many other points fall inside it on **every** dimension. Points with enough neighbours are **inliers**; points with too few are **outliers**.

![Comparison of the proposed algorithm with Robust Covariance, One-Class SVM and Isolation Forest](docs/comparison.png)

<sub>Yellow = inlier, purple = outlier. The number in the bottom-right corner of each subplot is that algorithm's run time.</sub>

---

## Contents

- [How it works](#how-it-works)
- [Vectorized with NumPy](#vectorized-with-numpy)
- [Run times](#run-times)
- [Setup and usage](#setup-and-usage)
- [Project structure](#project-structure)

---

## How it works

| Step | What happens |
|:---:|---|
| **1** | Choose a **threshold** (`thrs`) and a **coefficient** (`coef`). The threshold is the fraction of the data a point needs as neighbours to count as an inlier; the coefficient makes the windows wider or narrower. |
| **2** | Compute `n = number of points` and `limit = n × thrs`. |
| **3** | For every column compute a **boundary**: `boundary = coef × std(column)`. A point's window in that column is `[value − boundary, value + boundary]`. With 3 columns there are 3 boundaries, one per column. |
| **4** | For every point, count the other points that lie inside its window on **all** columns. If `count ≥ limit` the point is an **inlier**, otherwise it is an **outlier**. |

**Complexity:** O(n² · m) in the worst case, where *n* is the number of points and *m* the number of columns.

**Shortcut:** while scanning, the algorithm keeps a count (`hash_table`) of how often each point was found inside other points' windows. A point that has already been counted `limit` times is labelled an inlier without its own scan.

> **Note:** the neighbour relation isn't symmetric, because each point's window is centred on itself. So this shortcut speeds things up but is an approximation.

---

## Vectorized with NumPy

The neighbour search uses NumPy array operations instead of nested Python loops, which makes it about **27× faster** while giving exactly the same results.

---

## Run times

Time for one `fit_predict` call on 300 points in 2 dimensions. Each value is the median of 20 runs on the datasets in `comparison.py` (`random_state=42`).

| Algorithm | Single blob | Uneven blobs | Equal blobs | Moons | **Average** |
|---|---:|---:|---:|---:|---:|
| Robust Covariance | 27.6 ms | 29.7 ms | 31.6 ms | 29.4 ms | **29.5 ms** |
| One-Class SVM | 3.1 ms | 2.5 ms | 2.4 ms | 2.3 ms | **2.6 ms** |
| Isolation Forest | 114.5 ms | 115.9 ms | 116.0 ms | 117.2 ms | **115.9 ms** |
| **Proposed Algorithm** | 2.7 ms | 3.3 ms | 3.1 ms | 3.3 ms | **3.1 ms** |

The proposed algorithm is about as fast as One-Class SVM and much faster than Robust Covariance and Isolation Forest at this size. Because it is O(n²), its run time grows with the square of the number of points.

<sub>Times depend on the machine; these were measured with Python 3.10 on Windows 10.</sub>

---

## Setup and usage

Tested with **Python 3.10**.

```bash
pip install -r requirements.txt
python comparison.py
```

`comparison.py` runs the proposed algorithm next to Robust Covariance, One-Class SVM and Isolation Forest on 4 synthetic datasets, and saves the result to `docs/comparison.png`.

### Using the detector on your own data

```python
from OutlierDetection import OutlierDetection

model = OutlierDetection(thrs=0.025, coef=0.30, outlier_label=-1)
labels = model.fit_predict(X)     # 1 = inlier, -1 = outlier

new_labels = model.predict(X_new) # classify new points against the fitted data
```

| Parameter | Default | Meaning |
|---|---|---|
| `thrs` | `0.2` | Fraction of the data a point needs as neighbours to be an inlier |
| `coef` | `1` | Window half-width as a multiple of each column's standard deviation |
| `outlier_label` | `0` | Value returned for outliers. Use `-1` to match scikit-learn |

### Generating the test datasets

```python
from datasets import make_datasets

datasets = make_datasets(n_samples=300, outliers_fraction=0.2, n_features=2, random_state=42)
```

Set `random_state` to an integer to get the same data on every run, or leave it as `None` for new random data each time.

---

## Project structure

```
Outlier-Detection/
├── OutlierDetection.py   # the proposed algorithm
├── datasets.py           # 4 synthetic 2-D test datasets with uniform-noise outliers
├── comparison.py         # runs all 4 algorithms and plots the comparison grid
├── requirements.txt      # pinned library versions
└── docs/
    └── comparison.png    # comparison result
```
