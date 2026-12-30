"""Neural network with one hidden layer, trained with back propagation"""

import numpy as np
import scipy.io

from pml.mathutils.sigmoid import sigmoid, sigmoid_gradient
from pml.models.linear import Logistic
from pml.solvers import fmincg


def init_weights(inputL, outputL, random=np.random):
    """
    Random starting weights for one layer. They can't all be zero, because every
    hidden unit would then learn the same thing.
    :param inputL: Number of units feeding the layer, without the bias unit
    :param outputL: Number of units in the layer
    :param random: numpy random module or RandomState
    :return: Array[outputL, inputL + 1]
    """

    epsilon = np.sqrt(6) / np.sqrt(inputL + outputL)
    return random.uniform(-epsilon, epsilon, (outputL, inputL + 1))


def numerical_gradient(cost_func, theta, step=1e-4):
    """
    Estimate a gradient by nudging one weight at a time. Far too slow for
    training, but simple enough to trust when checking back propagation.
    :param cost_func: function called as cost_func(theta), returns the cost
    :param theta: Array[n_weights, 1]
    :param step: Size of the nudge in each direction
    :return: Array[n_weights, 1]
    """

    gradient = np.zeros(theta.shape)

    for p in range(theta.size):
        nudge = np.zeros(theta.shape)
        nudge[p] = step
        gradient[p] = (cost_func(theta + nudge) - cost_func(theta - nudge)) / (2 * step)

    return gradient


def gradient_difference(gradient, expected):
    """
    Relative difference between two gradients. Around 1e-9 means they agree.
    """

    return np.linalg.norm(gradient - expected) / np.linalg.norm(gradient + expected)


class NeuralNetwork(Logistic):
    """
    Neural network class: an input layer, one hidden layer and one output unit
    per label, all with sigmoid activation
    """

    def __init__(self, num_of_labels, hidden_layer_size=25, seed=None, **kwargs):
        """
        :param num_of_labels: Number of classes. Labels are 0 to num_of_labels - 1
        :param hidden_layer_size: Number of units in the hidden layer
        :param seed: Set to a number to get the same starting weights every time
        :param kwargs: normalize, max_iter, lambda_r, see LinearBase
        """

        kwargs['include_bias'] = True  # the layer sizes below rely on it
        super(NeuralNetwork, self).__init__(num_of_labels=num_of_labels, **kwargs)
        self.solver = 'neuralnetwork'
        self.hidden_size = hidden_layer_size
        self.seed = seed

    def load(self, file_name):
        """
        Use weights that are already trained, from a MATLAB file containing
        Theta1 (hidden layer) and Theta2 (output layer)
        """

        weights = scipy.io.loadmat(file_name)
        theta1, theta2 = weights['Theta1'], weights['Theta2']

        if theta2.shape != (self.num_of_labels, theta1.shape[0] + 1):
            raise ValueError("Theta1 {} and Theta2 {} do not fit a network with {} labels".format(
                theta1.shape, theta2.shape, self.num_of_labels))

        self.hidden_size = theta1.shape[0]
        self.theta_ = self._unroll(theta1, theta2)
        self.normalize = False  # there is no training data to take a scale from
        self.X_data = np.empty((0, theta1.shape[1]))  # no samples, but prepare() needs the width
        self.fitted_ = True

    def pre_fit(self, X, y, theta=None):
        """
        Prepare the data like the other models, then set the starting weights
        :param theta: Starting weights as one vector. None starts from random weights
        """

        self._check_labels(y)
        n_features = X.shape[1]
        n_weights = self.hidden_size * (n_features + 1) + self.num_of_labels * (self.hidden_size + 1)

        if theta is None:
            random = np.random.RandomState(self.seed)
            theta = self._unroll(init_weights(n_features, self.hidden_size, random),
                                 init_weights(self.hidden_size, self.num_of_labels, random))
        elif np.size(theta) != n_weights:
            raise ValueError("Expected {} weights but got {}".format(n_weights, np.size(theta)))

        X, y = super(NeuralNetwork, self).pre_fit(X, y, theta)
        return X, y

    def cost(self, X, y, theta=None, lambda_r=0):
        """
        Cost and its gradient. The model must be trained or loaded first
        :param X: Array[n_samples, n_features] of raw features
        :param y: Array[n_samples, 1] of labels
        :param theta: Weights as one vector. None uses the model's own
        :param lambda_r: Regularization parameter to reduce over-fitting
        :return: Tuple (cost, gradient), the gradient as one vector like theta
        """

        if not self.fitted:
            raise RuntimeError("Instance is currently not fitted")

        self._check_labels(y)
        return self._cost(self.prepare(X), y, self.theta_ if theta is None else theta, lambda_r)

    def _cost(self, X, y, theta, lambda_r=0):
        """Same as cost(), for data that already has its bias column. This is what the optimizer calls"""

        n_samples = X.shape[0]
        theta1, theta2 = self._roll(theta)
        y_label = self._recode_labels(y)
        z2, a2, z3 = self._ff_calc(X, theta1, theta2)

        # same as -y * log(h) - (1 - y) * log(1 - h) with h = sigmoid(z3), but
        # this form can't reach log(0) when the network is very sure
        first_term = np.sum(np.logaddexp(0, z3) - y_label * z3) / n_samples
        # the first column holds the bias weights, which are not regularized
        second_term = lambda_r / (2 * n_samples) * (np.sum(theta1[:, 1:] ** 2) + np.sum(theta2[:, 1:] ** 2))

        return first_term + second_term, self.bp(X, y_label, theta1, theta2, z2, a2, z3, lambda_r)

    def _ff_calc(self, X, theta1, theta2):
        """
        Feed forward through both layers, for all samples at once
        :return: Tuple (z2, a2, z3): hidden layer input, hidden layer output
        with its bias column, and output layer input
        """

        z2 = np.dot(X, theta1.T)
        a2 = np.insert(sigmoid(z2), 0, 1, axis=1)
        z3 = np.dot(a2, theta2.T)

        return z2, a2, z3

    def bp(self, X, y_label, theta1, theta2, z2, a2, z3, lambda_r):
        """
        Back propagation, for all samples at once
        :return: Gradient of the cost for every weight, as one vector
        """

        n_samples = X.shape[0]
        # error at the output, then each hidden unit's share of it
        delta3 = sigmoid(z3) - y_label
        delta2 = np.dot(delta3, theta2[:, 1:]) * sigmoid_gradient(z2)

        grad1 = np.dot(delta2.T, X) / n_samples
        grad2 = np.dot(delta3.T, a2) / n_samples
        grad1[:, 1:] += lambda_r / n_samples * theta1[:, 1:]
        grad2[:, 1:] += lambda_r / n_samples * theta2[:, 1:]

        return self._unroll(grad1, grad2)

    def train(self, X, y, theta=None, lambda_r=None, **kwargs):
        """
        Train the network with fmincg
        :param X: Array[n_samples, n_features] Training data
        :param y: Array[n_samples, 1] Training labels, from 0 to num_of_labels - 1
        :param theta: Starting weights as one vector. None starts from random weights
        :param lambda_r: Regularization parameter. (Default: value given to the constructor)
        :param iterations: Number of iterations. (Default: max_iter given to the constructor)
        """

        lambda_r = self.lambda_r if lambda_r is None else lambda_r
        X, y = self.pre_fit(X, y, theta)
        self.theta_, self.cost_history_, _ = fmincg(self._cost, X, y, self.theta_, lambda_r=lambda_r,
                                                    max_iter=kwargs.get('iterations', self.iterations))

    def predict(self, X=None):
        """
        Predict the label of each sample
        :param X: One sample or Array[n_samples, n_features] of raw features.
        None uses the data the model was trained on
        :return: Array[n_samples, 1] of labels
        """

        if not self.fitted:
            raise RuntimeError("Instance is currently not fitted")

        _, _, z3 = self._ff_calc(self.prepare(X), *self._roll(self.theta_))
        return np.argmax(z3, axis=1)[:, None]

    def _roll(self, theta):
        """Split the single vector the optimizer works on into the two weight matrices"""

        theta = np.asarray(theta)
        split = theta.size - self.num_of_labels * (self.hidden_size + 1)

        return (theta[:split].reshape(self.hidden_size, -1),
                theta[split:].reshape(self.num_of_labels, self.hidden_size + 1))

    def _unroll(self, theta1, theta2):
        """Join two weight matrices into a single vector"""

        return np.concatenate([theta1.ravel(), theta2.ravel()])[:, None]

    def _check_labels(self, y):
        """Labels that start at 1, like the course data, would silently train the wrong units"""

        if np.min(y) < 0 or np.max(y) >= self.num_of_labels:
            raise ValueError("Labels must be from 0 to {}, see PolyFeatures.zeroalign".format(self.num_of_labels - 1))

    def _recode_labels(self, y):
        """Turn each label into a row with a 1 in that label's column and 0 elsewhere"""

        return np.eye(self.num_of_labels)[np.ravel(y).astype(int)]
