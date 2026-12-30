"""Tests for the neural network: gradient check, course reference values and training"""

import numpy as np
import pytest

from pml.data.loader import load_matdata
from pml.ml.neuralnet import NeuralNetwork, gradient_difference, numerical_gradient
from pml.models.linear import Logistic
from pml.pmldemo import sample
from pml.preprocessing import PolyFeatures


@pytest.fixture(scope='module')
def digits():
    X, y = load_matdata(file_name=sample('ex3data1.mat'))
    return X, PolyFeatures.zeroalign(y.astype(int))


@pytest.fixture
def course_network():
    model = NeuralNetwork(num_of_labels=10)
    model.load(sample('ex3weights.mat'))
    return model


@pytest.fixture
def small():
    """A small trained network with 4 features, 5 hidden units and 3 labels"""
    random = np.random.RandomState(1)
    X, y = random.normal(size=(12, 4)), np.arange(12)[:, None] % 3
    model = NeuralNetwork(num_of_labels=3, hidden_layer_size=5, seed=1, max_iter=5)
    model.train(X, y)
    return model, X, y


# --- gradient check -----------------------------------------------------------

@pytest.mark.parametrize('lambda_r', [0, 1, 3])
def test_backprop_matches_numerical_gradient(small, lambda_r):
    model, X, y = small
    _, gradient = model.cost(X, y, lambda_r=lambda_r)
    expected = numerical_gradient(lambda theta: model.cost(X, y, theta, lambda_r)[0], model.theta_)
    assert gradient_difference(gradient, expected) < 1e-7


@pytest.mark.parametrize('lambda_r', [0, 1])
def test_backprop_matches_numerical_gradient_on_digits(course_network, digits, lambda_r):
    X, y = digits
    X, y = X[::500], y[::500]  # one of each digit, checked for all 10,285 weights
    _, gradient = course_network.cost(X, y, lambda_r=lambda_r)
    expected = numerical_gradient(lambda theta: course_network.cost(X, y, theta, lambda_r)[0], course_network.theta_)
    assert gradient_difference(gradient, expected) < 1e-7


def test_gradient_check_notices_a_small_mistake(small):
    """The check is only worth having if it fails when one layer is slightly off"""
    model, X, y = small
    _, gradient = model.cost(X, y)
    expected = numerical_gradient(lambda theta: model.cost(X, y, theta)[0], model.theta_)
    gradient[:25] *= 1.01
    assert gradient_difference(gradient, expected) > 1e-5


# --- reference values from the course -----------------------------------------

@pytest.mark.parametrize('lambda_r, expected', [(0, 0.287629), (1, 0.383770)])
def test_cost_reference_values(course_network, digits, lambda_r, expected):
    """The 2017 branch gave 0.379046 for lambda 1: it left out a row of weights, not the bias column"""
    assert course_network.cost(*digits, lambda_r=lambda_r)[0] == pytest.approx(expected, abs=1e-6)


def test_course_weights_accuracy(course_network, digits):
    X, y = digits
    assert np.mean(course_network.predict(X) == y) == pytest.approx(0.975, abs=0.001)


# --- training and predicting --------------------------------------------------

def test_learns_xor():
    """No straight line separates these classes, so logistic regression can't do it"""
    X, y = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]), np.array([[0], [1], [1], [0]])
    network = NeuralNetwork(num_of_labels=2, hidden_layer_size=4, seed=0, max_iter=200)
    network.train(X, y)
    np.testing.assert_array_equal(network.predict(X), y)
    logistic = Logistic(num_of_labels=2, max_iter=200)
    logistic.train(X, y)
    assert np.mean(logistic.predict(X) == y) < 1


def test_beats_logistic_regression_on_unseen_digits(digits):
    X, y = digits
    order = np.random.RandomState(0).permutation(len(y))
    train, test = order[:4000], order[4000:]
    network = NeuralNetwork(num_of_labels=10, seed=0, max_iter=100, lambda_r=1)
    network.train(X[train], y[train])
    logistic = Logistic(num_of_labels=10, max_iter=50, lambda_r=0.1)
    logistic.train(X[train], y[train])
    assert np.mean(network.predict(X[test]) == y[test]) > np.mean(logistic.predict(X[test]) == y[test])


def test_seed_makes_training_repeatable(small):
    model, X, y = small
    first = model.theta_
    model.train(X, y)
    np.testing.assert_array_equal(model.theta_, first)
    model.seed = 2
    model.train(X, y)
    assert not np.allclose(model.theta_, first)


def test_training_can_start_from_given_weights(small):
    model, X, y = small
    start = model.theta_.copy()
    before = model.cost(X, y)[0]
    model.train(X, y, theta=start, iterations=20)
    assert model.cost(X, y)[0] < before
    with pytest.raises(ValueError, match='weights'):
        model.train(X, y, theta=start[:-1])


def test_lambda_from_constructor_is_used(small):
    _, X, y = small
    in_constructor = NeuralNetwork(num_of_labels=3, hidden_layer_size=5, seed=1, lambda_r=2)
    in_constructor.train(X, y)
    in_train = NeuralNetwork(num_of_labels=3, hidden_layer_size=5, seed=1)
    in_train.train(X, y, lambda_r=2)
    np.testing.assert_array_equal(in_constructor.theta_, in_train.theta_)


@pytest.mark.parametrize('normalize', [False, True])
def test_single_rows_match_batch(small, normalize):
    _, X, y = small
    model = NeuralNetwork(num_of_labels=3, hidden_layer_size=5, seed=1, normalize=normalize)
    model.train(X, y)
    singles = np.vstack([model.predict(row) for row in X])
    np.testing.assert_array_equal(singles, model.predict(X))
    np.testing.assert_array_equal(model.predict(), model.predict(X))


def test_rejects_labels_that_start_at_one(small):
    _, X, y = small
    with pytest.raises(ValueError, match='Labels'):
        NeuralNetwork(num_of_labels=3).train(X, y + 1)


def test_must_be_trained_first():
    with pytest.raises(RuntimeError, match='not fitted'):
        NeuralNetwork(num_of_labels=3).predict([[1, 2]])
