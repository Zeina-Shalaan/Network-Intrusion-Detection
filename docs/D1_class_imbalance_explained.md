# Class Imbalance Measurement (D1) — Explained

This document explains why we measured class imbalance before training any model for the UNSW-NB15 network intrusion detection project, which files were added, what every code cell does, and what the results mean for Research Question 3.

## 1. Why We Measured Imbalance First (And Why It Matters for RQ3)

Our project's Research Question 3 (RQ3) asks:

> "How does class imbalance affect the detection of rare attack categories?"

Before we can answer *how* imbalance affects detection, we need to know *where* the imbalance actually is and how severe it is. UNSW-NB15 has two possible targets:

- **`label`** (binary): 0 = Normal, 1 = Attack. This is what Mira, Menna, Zeina and I use for our main models.
- **`attack_cat`** (multiclass): Normal plus 9 attack types (Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms).

Most intrusion-detection papers assume that "imbalance" means "very few attacks hidden in lots of normal traffic." D1 checks whether that is true for our files. If it isn't, RQ3 has to be framed differently, and the later steps (D4 imbalance strategies, D5 per-category recall, D6 multiclass) have to target the right problem.

D1 trains no model. It is a measurement step, and every later RQ3 result builds on it.

## 2. Files Added (And the Idea Behind Each)

No shared files in `src/` were modified, so nothing in Mira's, Menna's or Zeina's code changes.

| File | Why it exists |
|---|---|
| `notebooks/08_rq3.ipynb` | My RQ3 notebook. D1 is its first section; D4–D6 will be added below it later. |
| `results/attack_cat_distribution.csv` | Per-category counts, percentages and imbalance ratios for train and test. Used in the RQ3 report section and slides. |
| `results/binary_distribution.csv` | Normal vs. Attack counts and percentages for train and test. |
| `docs/D1_class_imbalance_explained.md` | This explanation. |

The notebook uses the team's shared loaders (`load_train()`, `load_test()` from `src/data.py`), so it reads exactly the same files as everyone else.

## 3. Step-by-Step Walkthrough of the D1 Section of `notebooks/08_rq3.ipynb`

### Code Cell 1 — Load Both Files

```python
import os; os.chdir("..")   # run from the repo root, like the other notebooks
import pandas as pd
from src.data import load_train, load_test

train, test = load_train(), load_test()
print("train:", train.shape, "| test:", test.shape)
```

**What it does:** Loads the official training and testing CSVs through the team's shared loader functions.

**Why:** Using the shared loaders (instead of reading the CSV directly) guarantees that I'm looking at the same data as the rest of the team. Unlike every other notebook, D1 *does* load the test file. This doesn't break fairness rule 1, because I'm only counting labels, not training, tuning or choosing anything based on test performance. The plan asks for the test counts explicitly.

**Output:** `train: (175341, 45) | test: (82332, 45)`. The row counts match the official numbers in the project plan (175,341 and 82,332).

### Code Cell 2 — Sanity Check: Do the Two Targets Agree?

```python
for name, df in [("train", train), ("test", test)]:
    agree = ((df["label"] == 0) == (df["attack_cat"] == "Normal")).all()
    print(name, "label/attack_cat agree:", agree,
          "| missing attack_cat:", df["attack_cat"].isna().sum())
```

**What it does:** Checks, row by row, that `label` is 0 exactly when `attack_cat` is `"Normal"`, and that no `attack_cat` values are missing.

**Why:** D5 and D6 rely on `attack_cat` to group binary predictions by attack type. If the two columns disagreed (e.g. a row with `label = 1` but `attack_cat = "Normal"`), per-category recall would be wrong. This repeats Menna's check A3.3 from my side because my whole package depends on it.

**Output:** `True` and `0` missing for both train and test. The two targets agree everywhere.

### Code Cell 3 — Per-Category Distribution and Imbalance Ratio

```python
def summary(df, split):
    counts = df["attack_cat"].value_counts()
    return pd.DataFrame({
        f"{split}_count": counts,
        f"{split}_pct": (100 * counts / len(df)).round(2),
        f"{split}_imbalance_ratio": (counts["Normal"] / counts).round(1),
    })

table = summary(train, "train").join(summary(test, "test"))
table.index.name = "attack_cat"
table = table.sort_values("train_count", ascending=False)
table.to_csv("results/d1_attack_cat_distribution.csv")
table
```

**What it does:**
- `value_counts()` counts how many rows belong to each `attack_cat`.
- `pct` turns each count into a percentage of all rows in that file.
- `imbalance_ratio` = Normal count ÷ class count. It answers "how many Normal flows are there for every one flow of this class?" A ratio of 1 means balanced with Normal; a ratio of 400 means 400 Normal flows for each one of this class.
- `summary()` is written once and applied to both files, then `.join()` puts train and test side by side so they can be compared row by row.

**Output:**

| attack_cat | train count | train % | train ratio | test count | test % | test ratio |
|:---|---:|---:|---:|---:|---:|---:|
| Normal | 56,000 | 31.94 | 1.0 | 37,000 | 44.94 | 1.0 |
| Generic | 40,000 | 22.81 | 1.4 | 18,871 | 22.92 | 2.0 |
| Exploits | 33,393 | 19.04 | 1.7 | 11,132 | 13.52 | 3.3 |
| Fuzzers | 18,184 | 10.37 | 3.1 | 6,062 | 7.36 | 6.1 |
| DoS | 12,264 | 6.99 | 4.6 | 4,089 | 4.97 | 9.0 |
| Reconnaissance | 10,491 | 5.98 | 5.3 | 3,496 | 4.25 | 10.6 |
| Analysis | 2,000 | 1.14 | 28.0 | 677 | 0.82 | 54.7 |
| Backdoor | 1,746 | 1.00 | 32.1 | 583 | 0.71 | 63.5 |
| Shellcode | 1,133 | 0.65 | 49.4 | 378 | 0.46 | 97.9 |
| Worms | 130 | 0.07 | 430.8 | 44 | 0.05 | 840.9 |

**How to read it:** Take Worms in train. There are 130 Worms flows, which is 0.07% of the training file, and there are 430.8 Normal flows for every Worms flow. In test, the same ratio is 840.9, so Worms is even rarer relative to Normal there.

### Code Cell 4 — Binary Distribution (Normal vs. Attack)

```python
binary = pd.DataFrame({
    "train_count": train["label"].value_counts(),
    "train_pct": (100 * train["label"].value_counts(normalize=True)).round(2),
    "test_count": test["label"].value_counts(),
    "test_pct": (100 * test["label"].value_counts(normalize=True)).round(2),
}).rename(index={0: "Normal (0)", 1: "Attack (1)"})
binary.to_csv("results/d1_binary_distribution.csv")
binary
```

**What it does:** The same idea as Cell 3, but for the binary `label` that our four main models predict. `normalize=True` makes `value_counts()` return fractions, which are multiplied by 100 for percentages.

**Output:**

| label | train count | train % | test count | test % |
|:---|---:|---:|---:|---:|
| Attack (1) | 119,341 | 68.06 | 45,332 | 55.06 |
| Normal (0) | 56,000 | 31.94 | 37,000 | 44.94 |

### Code Cell 5 — Size of the Rare Group and How Noisy Rare Scores Will Be

```python
rare = ["Analysis", "Backdoor", "Shellcode", "Worms"]
for split, df in [("train", train), ("test", test)]:
    n = df["attack_cat"].isin(rare).sum()
    print(split, "rare rows:", n, f"({100 * n / len(df):.2f}%)")
print("1 Worms test row =", round(100 / table.loc["Worms", "test_count"], 2), "recall points")
```

**What it does:** Adds up the four smallest categories (the ones the plan calls "tiny") and works out how much one single test row of Worms is worth in recall.

**Why:** Recall for a class = caught ÷ total in that class. With only 44 Worms in test, catching one more or one fewer changes Worms recall by 1/44 = 2.27 percentage points. For Analysis (677 test rows), one row is only 0.15 points. This tells us in advance which per-class scores in D5 and D6 we can trust and which will jump around by chance.

**Output:**
- Train: 5,009 rare rows (2.86% of the file)
- Test: 1,682 rare rows (2.04% of the file)
- 1 Worms test row = 2.27 recall points

## 4. What the Results Mean

**Finding 1: The binary task is *not* imbalanced the usual way.** Attacks are the **majority**: 68% of the training file and 55% of the test file. A model that always predicts "Attack" would already get 68% training accuracy. (This is the floor Mira's dummy baseline measures.) So the textbook worry of "too few attacks to learn from" doesn't apply to the binary label here, and RQ3 should not be framed around it.

**Finding 2: The real imbalance is *between* attack categories.** Generic alone has 40,000 training rows, while Worms has 130, a 308× gap between two attack types. The four smallest categories (Analysis, Backdoor, Shellcode, Worms) together make up under 3% of the data. A binary model can reach a high overall attack recall simply by catching Generic and Exploits well, while missing most Worms or Backdoor flows, and the overall number would hide that. This is exactly what D5 tests.

**Finding 3: Train and test are mixed differently.** Normal traffic goes from 31.9% of training rows to 44.9% of test rows, and every attack category's imbalance ratio roughly doubles in test (e.g. Worms 430.8 → 840.9, Generic 1.4 → 2.0). The official UNSW split was not a random shuffle, so models tuned on training-file CV will meet a different class mix at test time. We should expect a CV-to-test drop, especially in precision and FPR, and Mira's B7 analysis should mention this as one cause.

**Finding 4: Rare-class test scores will be noisy.** With 44 Worms test rows, one flow is worth 2.27 recall points. Per-class results for Worms (and to a lesser extent Shellcode and Backdoor) must always be reported with their counts beside them. As a secondary view, we can group the four rarest categories into one "rare" bucket (1,682 test rows), as the risk table in the project plan suggests.

### What this changes in the rest of RQ3

| Step | Effect of D1 |
|---|---|
| D4 — imbalance strategies | Strategies (class_weight, oversampling, SMOTE, under+over) should be compared on the **multiclass** task, where the imbalance really is. Macro-F1 is the main metric, since it weighs Worms as much as Generic. |
| D4 — SMOTE settings | Worms has 130 training rows, so about 104 per CV training fold. `k_neighbors=3` is safe; much larger values would leave too few neighbours in some folds. |
| D5 — per-category recall | The key test: does high overall binary recall hide low recall on the rare four? |
| D6 — multiclass | Always print the class count next to each per-class score. |

## 5. One-Paragraph Summary for the Team / Presentation

"For D1, we measured class balance in the official UNSW-NB15 files before training anything. The binary label is not imbalanced the usual way: attacks are the majority (68% of training rows, 55% of test rows). The real imbalance is between attack categories. Generic has 40,000 training flows, while Worms has only 130, and the four rarest categories (Analysis, Backdoor, Shellcode, Worms) together make up under 3% of the data, with imbalance ratios up to 431:1 against Normal in train and 841:1 in test. The test file also contains proportionally more Normal traffic (45% vs. 32%), so a CV-to-test drop is expected. RQ3 therefore focuses on whether models miss rare attack *types*, using macro-F1 and per-category recall, with class counts always shown because one Worms test flow is worth 2.3 recall points."
