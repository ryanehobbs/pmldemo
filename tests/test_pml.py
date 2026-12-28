"""Tests for pmldemo: optimizers against SciPy, plus one test per bug fixed in 1.1"""

import os

import numpy as np
import pytest
from scipy.optimize import minimize

import pml
from pml.data import loader
from pml.models.linear import Linear, Logistic
from pml.preprocessing import PolyFeatures
from pml.solvers import fmincg, fminfunc

SAMPLES = os.path.join(os.path.dirname(pml.__file__), 'samples')


def sample(name):
    return os.path.join(SAMPLES, name)


def logistic_cost(X, y, theta, lambda_r=0):
    """Independent logistic cost and gradient, used as the reference"""
    n = len(y)
    z = X.dot(theta)
    weights = theta.copy()
    weights[0] = 0
    cost = np.mean(np.logaddexp(0, z) - y * z) + lambda_r / (2 * n) * weights.dot(weights)
    grad = X.T.dot(1 / (1 + np.exp(-z)) - y) / n + lambda_r * weights / n
    return cost, grad


def scipy_logistic(X, y, lambda_r=0):
    """Minimum cost found by SciPy. X is raw, the bias column is added here"""
    X = np.insert(X, 0, 1, axis=1)
    y = np.ravel(y).astype(float)
    result = minimize(lambda t: logistic_cost(X, y, t, lambda_r), np.zeros(X.shape[1]),
                      jac=True, method='BFGS', options={'maxiter': 5000, 'gtol': 1e-8})
    return result.fun


def cost_of(theta, X, y, lambda_r=0):
    X = np.insert(X, 0, 1, axis=1)
    return logistic_cost(X, np.ravel(y).astype(float), np.asarray(theta).ravel(), lambda_r)[0]


@pytest.fixture
def exam():
    return loader.load_data(source=sample('sample_data3.txt'), columns=3, features=[1, 2])


@pytest.fixture
def chips():
    X, y = loader.load_data(source=sample('sample_data4.txt'), columns=3, features=[1, 2])
    return PolyFeatures(degrees=6).mapfeatures(X), y


@pytest.fixture
def houses():
    return loader.load_data(source=sample('sample_data2.txt'), columns=3, features=[1, 2])


@pytest.fixture(scope='module')
def digits():
    X, y = loader.load_matdata(file_name=sample('ex3data1.mat'))
    return X, PolyFeatures.zeroalign(y.astype(int))


# --- optimizers against SciPy -------------------------------------------------

def test_fminfunc_matches_scipy(exam):
    X, y = exam
    model = Logistic(max_iter=400)
    model.train(X, y)
    assert cost_of(model.theta_, X, y) == pytest.approx(scipy_logistic(X, y), rel=1e-6)


def test_fminfunc_regularized_matches_scipy(chips):
    X, y = chips
    model = Logistic(max_iter=400)
    model.train(X, y, lambda_r=1)
    assert cost_of(model.theta_, X, y, 1) == pytest.approx(scipy_logistic(X, y, 1), rel=1e-6)


def test_multiclass_regularized_matches_scipy(chips):
    X, y = chips
    model = Logistic(num_of_labels=2, max_iter=400)
    model.train(X, y, lambda_r=1)
    expected = scipy_logistic(X, y, 1)
    # classifier 1 is "y == 1", classifier 0 is its mirror image
    assert cost_of(model.theta_[1], X, y, 1) == pytest.approx(expected, rel=1e-5)
    assert cost_of(model.theta_[0], X, 1 - y, 1) == pytest.approx(expected, rel=1e-5)


def test_normal_equation_matches_lstsq(houses):
    X, y = houses
    model = Linear(solver='normal')
    model.train(X, y)
    expected = np.linalg.lstsq(np.insert(X, 0, 1, axis=1), y, rcond=None)[0]
    np.testing.assert_allclose(np.asarray(model.theta_), expected, rtol=1e-6)


def test_cost_and_gradient_reference_values():
    X = np.arange(1, 16).reshape(5, -1, order='F') / 10
    y = np.array([[1], [0], [1], [0], [1]])
    cost, grad = Logistic(num_of_labels=10).cost(X, y, [-2, -1, 1, 2], lambda_r=3, refit=True)
    assert cost == pytest.approx(2.534819, abs=1e-6)
    np.testing.assert_allclose(grad.ravel(), [0.146561, -0.548558, 0.724722, 1.398003], atol=1e-6)


# --- bugs fixed in 1.1 --------------------------------------------------------

def test_multiclass_uses_lambda(digits):
    X, y = digits
    X, y = X[::10], y[::10]
    plain = Logistic(num_of_labels=10, max_iter=20)
    plain.train(X, y, lambda_r=0)
    regularized = Logistic(num_of_labels=10, max_iter=20)
    regularized.train(X, y, lambda_r=100)
    assert np.linalg.norm(regularized.theta_[:, 1:]) < 0.5 * np.linalg.norm(plain.theta_[:, 1:])


def test_lambda_from_constructor_is_used(chips):
    X, y = chips
    in_constructor = Logistic(max_iter=400, lambda_r=1)
    in_constructor.train(X, y)
    in_train = Logistic(max_iter=400)
    in_train.train(X, y, lambda_r=1)
    np.testing.assert_allclose(in_constructor.theta_, in_train.theta_)


def test_gradient_descent_uses_lambda(chips):
    X, y = chips
    plain = Logistic(max_iter=500)
    plain.train(X, y, alpha=1, fmin=False)
    regularized = Logistic(max_iter=500)
    regularized.train(X, y, alpha=1, fmin=False, lambda_r=10)
    assert np.linalg.norm(regularized.theta_[1:]) < 0.5 * np.linalg.norm(plain.theta_[1:])


def test_fminfunc_leaves_initial_theta_alone(exam):
    X, y = exam
    X = np.insert(X, 0, 1, axis=1)
    y = y.astype(float)

    def cost(X, y, theta, lambda_r=0):
        value, grad = logistic_cost(X, y.ravel(), np.asarray(theta).ravel(), lambda_r)
        return value, grad[:, None]

    initial = np.zeros((3, 1))
    theta, _ = fminfunc(cost, X, y, initial, max_iter=400)
    assert np.any(theta != 0)
    assert np.all(initial == 0)


def test_logistic_batch_predict_matches_training_predictions(exam):
    X, y = exam
    model = Logistic(max_iter=400)
    model.train(X, y)
    np.testing.assert_array_equal(model.predict(X), model.predict())
    np.testing.assert_array_equal(model.predict(X[:3]), model.predict()[:3])


@pytest.mark.parametrize('normalize', [False, True])
def test_linear_batch_predict_matches_single_rows(houses, normalize):
    X, y = houses
    X = X / [1000, 1]  # keeps gradient descent stable without normalization
    model = Linear(solver='linear', normalize=normalize, max_iter=200)
    model.train(X, y, alpha=0.01)
    singles = np.vstack([model.predict(row) for row in X[:5]])
    np.testing.assert_allclose(model.predict(X[:5]), singles, rtol=1e-6)


def test_normalized_logistic_predicts_on_raw_rows(exam):
    X, y = exam
    model = Logistic(normalize=True, max_iter=400)
    model.train(X, y)
    np.testing.assert_array_equal(model.predict(X), model.predict())


def test_multiclass_predicts_a_single_row(digits):
    X, y = digits
    X, y = X[::10], y[::10]
    model = Logistic(num_of_labels=10, max_iter=20)
    model.train(X, y)
    batch = model.predict(X[-3:])
    singles = np.vstack([model.predict(row) for row in X[-3:]])
    np.testing.assert_array_equal(singles, batch)


def test_predict_rejects_wrong_feature_count(exam):
    X, y = exam
    model = Logistic(max_iter=400)
    model.train(X, y)
    with pytest.raises(ValueError, match='features'):
        model.predict(X[:, :1])


def test_model_can_be_trained_again(exam):
    X, y = exam
    fresh = Logistic(max_iter=400)
    fresh.train(X[:80], y[:80])
    reused = Logistic(max_iter=400)
    reused.train(X, y)
    reused.train(X[:80], y[:80])
    np.testing.assert_allclose(reused.theta_, fresh.theta_)


def test_training_can_start_from_given_theta(houses):
    X, y = houses
    start = [340000., 100000., -5000.]
    model = Linear(solver='linear', normalize=True)
    model.train(X, y, theta=start, alpha=0.01, iterations=3000)
    expected = Linear(solver='normal')
    expected.train(X, y)
    np.testing.assert_allclose(model.predict(X), expected.predict(X), rtol=1e-3)
    assert start == [340000., 100000., -5000.]


def test_fmincg_line_search_on_steep_function():
    """The 2017 line search compared against step + slope instead of step * slope,
    so it gave up on steep functions"""
    scale = np.array([[1.], [10.], [1000.]])

    def quadratic(X, y, theta, lambda_r=0):
        return 0.5 * np.sum(scale * (theta - 1) ** 2), scale * (theta - 1)

    theta, _, _ = fmincg(quadratic, None, np.zeros(1), np.zeros((3, 1)), max_iter=100)
    np.testing.assert_allclose(theta, np.ones((3, 1)), atol=1e-4)


def test_load_data_accepts_positional_source():
    X, y = loader.load_data(sample('sample_data3.txt'), columns=3, features=[1, 2])
    assert X.shape == (100, 2)
    assert y.shape == (100, 1)


# --- end to end ---------------------------------------------------------------

def test_digits_on_unseen_data(digits):
    X, y = digits
    order = np.random.RandomState(0).permutation(len(y))
    train, test = order[:4000], order[4000:]
    model = Logistic(num_of_labels=10, max_iter=50)
    model.train(X[train], y[train], lambda_r=0.1)
    assert np.mean(model.predict(X[test]) == y[test]) > 0.85


def test_demo_runs(capsys):
    from pml import pmldemo
    pmldemo.main()
    assert 'unseen data' in capsys.readouterr().out
