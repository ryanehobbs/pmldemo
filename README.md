# pmldemo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ryanehobbs/pmldemo/blob/master/pmldemo.ipynb)

Classic machine learning algorithms written from scratch in Python and NumPy, including the optimizers.

![Left: a curved boundary separating microchips that passed from those that failed. Right: 24 unseen handwritten digits with the model's guesses, 22 of them correct.](docs/results.png)

I wrote this in early 2017 to learn how machine learning works underneath the libraries. For real work, use [scikit-learn](https://scikit-learn.org).

- **v1.0.0** is the project exactly as I left it in March 2017, bugs included.
- **v1.1.0** is the same project with the bugs fixed and tests added.
- **v2.0.0** finishes the neural network I started in 2017.

## What's in it

| Area | Implementation | Code |
|---|---|---|
| Linear regression | Batch gradient descent and the normal equation | `pml/models/linear.py`, `pml/solvers/linear.py` |
| Logistic regression | Binary, with L2 regularization | `pml/models/linear.py` |
| Multiclass | One-vs-all logistic regression | `pml/models/__init__.py` |
| Neural network | One hidden layer, trained with back propagation | `pml/ml/neuralnet.py` |
| `fminfunc` | BFGS trust-region optimizer with double dogleg steps and Cholesky updates | `pml/solvers/__init__.py` |
| `fmincg` | Conjugate gradient optimizer | `pml/solvers/__init__.py` |
| Preprocessing | Polynomial features | `pml/preprocessing/__init__.py` |

The project started with a perceptron and Adaline, which are still in the commit history.

## Running it

**In your browser:** [open the notebook in Colab](https://colab.research.google.com/github/ryanehobbs/pmldemo/blob/master/pmldemo.ipynb). There is nothing to install, but you need a Google account. You can also [read it with its results](pmldemo.ipynb) on GitHub.

**On your computer,** from the repository root:

```
pip install -r requirements.txt
python -m pml.pmldemo
```

To run the tests:

```
pip install pytest
python -m pytest
```

## Using it

```python
from pml.data.loader import load_data
from pml.models.linear import Logistic

X, y = load_data('pml/samples/sample_data3.txt', columns=3, features=[1, 2])

model = Logistic(max_iter=400)
model.train(X, y)
model.predict([[45, 85], [30, 40]])   # one row per student: 1 = admitted, 0 = not
```

## Results

Checked in December 2026 on Python 3.14 and NumPy 2.5:

| Data | Result |
|---|---|
| Exam scores, logistic regression | Final cost 0.203498, same as SciPy's BFGS |
| Two-feature data with degree-6 polynomials, lambda = 1 | Final cost 0.529003, same as SciPy's BFGS |
| Handwritten digits, 10 classes, lambda = 0.1 | **90.1% on unseen data**, 95.4% on training data |
| Handwritten digits, neural network with 25 hidden units | **92.9% on unseen data** |

The digits figures are averages over 10 random splits of 4,000 training and 1,000 test samples. The network's lambda and iteration count were picked for each split using only its training samples. Logistic regression tuned the same way reaches 90.3%.

The network's gradients match a numerical estimate for all 10,285 weights, with a relative difference below 1e-9. With the course's trained weights it gives the course's published costs, 0.287629 and 0.383770 (lambda = 1).

## What I'd do differently now

- Hold out test data from the start. The 2017 version only reported training accuracy, which was about five points too flattering.
- Check every optimizer against a trusted one in automated tests. That would have caught most of the bugs fixed in 1.1.
- Finish the gradient check before anything else. The 2017 back propagation was right, but its regularized cost was not, and the check I never finished would have shown it.
- Prepare data for training and prediction in matching code, so the two can't drift apart.

## Credits

- The exercises and sample data come from Andrew Ng's Machine Learning course on Coursera.
- `fmincg` is a Python port of Carl Edward Rasmussen's conjugate gradient minimizer.
- `fminfunc` is modeled on `fminunc` from [GNU Octave](https://octave.org), which is licensed under the GNU GPL, version 3 or later.
