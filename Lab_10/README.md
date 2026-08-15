# Lab 10 — Learning the XOR Boolean Function Using an MLP

Implements a multi-layer perceptron that learns XOR, three times over: **Keras**, **PyTorch**, and
the **TensorFlow low-level API**. Includes the optional exercises — decision boundaries, a
cross-library comparison, and a hyperparameter study.

## Files

| File | Description |
|---|---|
| `2547158_Lab_10.ipynb` | The notebook (executed, with outputs) — main submission |
| `2547158_Lab_10.html` | Static HTML export |
| `requirements.txt` | Pinned dependencies |
| `Lab Exercise 10_ Learning the XOR Boolean Function Using an MLP.md` | The assignment brief |

## Environment — read this first

**This lab needs Python 3.13, not the system default 3.14.** TensorFlow publishes no wheel for
Python 3.14 (no `cp314` build exists on PyPI, not even nightly), so the notebook runs in a dedicated
3.13 virtual environment. PyTorch and Keras would work on 3.14; TensorFlow is the constraint.

Setup, from this directory:

```bash
brew install python@3.13
/opt/homebrew/bin/python3.13 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name ml-lab10 \
    --display-name "Python 3.13 (ML Lab 10)"
```

The notebook is saved against the **`ml-lab10`** kernel — select *Python 3.13 (ML Lab 10)* in
Jupyter. `.venv/` is gitignored.

## Running it

```bash
# interactively
.venv/bin/jupyter lab 2547158_Lab_10.ipynb

# or headless, re-executing every cell in place
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=900 2547158_Lab_10.ipynb

# regenerate the HTML export
.venv/bin/jupyter nbconvert --to html 2547158_Lab_10.ipynb
```

Full run takes roughly two minutes on CPU. The notebook `assert`s that each of the three
implementations predicts all 4 XOR combinations correctly, so a failed run stops loudly rather than
producing a quietly wrong report.

## What the notebook shows

| Step | Content |
|---|---|
| 1 | XOR dataset; a single-layer perceptron gets **2/4** and stalls at loss ln 2 — the motivation for a hidden layer |
| 2 | **Keras** — `Sequential`, `compile`, `fit` |
| 3 | **PyTorch** — hand-written training loop, `BCEWithLogitsLoss` |
| 4 | **TensorFlow low-level** — raw `tf.Variable`s, `tf.GradientTape`, `@tf.function` |
| 5 | Decision boundaries for all three |
| 6 | Training curves, timings and output agreement across libraries |
| 7 | Hyperparameter study over 10 seeds per configuration — neurons, activation, learning rate, epochs |
| 8 | Reading the learned weights: hidden units become **OR** and **AND**, output computes `OR AND NOT(AND)` |
| 9 | Summary table and key findings |

All three implementations share the same architecture (2 → 4 tanh → 1 sigmoid, 17 parameters),
loss (binary cross-entropy), optimizer (Adam, lr = 0.05) and budget (500 epochs), so the Step 6
comparison is like-for-like. Every hyperparameter claim is measured across 10 random seeds and
reported as a success rate — a single run would overstate reliability, since XOR training is
genuinely initialisation-sensitive.

## PDF

Export from the HTML via the browser's print-to-PDF, matching how the other labs' PDFs were made.
