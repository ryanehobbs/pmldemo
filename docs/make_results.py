"""Draws docs/results.png for the README. Needs matplotlib.

Run from the repository root: python -m docs.make_results
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from pml.data.loader import load_data, load_matdata
from pml.models.linear import Logistic
from pml.pmldemo import sample
from pml.preprocessing import PolyFeatures

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK_2, GRID, BLUE, ORANGE = '#191919', '#666666', '#e7e7e7', '#257de0', '#f47230'
plt.rcParams['font.family'] = ['Segoe UI', 'DejaVu Sans']


def heading(fig, x, title, subtitle):
    fig.text(x, 0.945, title, fontsize=14, fontweight='semibold', color=INK)
    fig.text(x, 0.895, subtitle, fontsize=10.5, color=INK_2)


def draw_boundary(ax):
    X, y = load_data(sample('sample_data4.txt'), columns=3, features=[1, 2])
    poly = PolyFeatures(degrees=6)
    model = Logistic(max_iter=400)
    model.train(poly.mapfeatures(X), y, lambda_r=1)

    grid = np.linspace(-1.1, 1.3, 300)
    a, b = np.meshgrid(grid, grid)
    points = poly.mapfeatures(np.column_stack([a.ravel(), b.ravel()]))
    score = np.asarray(model.prepare(points).dot(model.theta_)).reshape(a.shape)
    ax.contour(a, b, score, levels=[0], colors=INK, linewidths=2)

    passed = y.ravel() == 1
    ax.scatter(*X[passed].T, s=50, color=BLUE, edgecolor='white', linewidth=1, label='Passed', zorder=3)
    ax.scatter(*X[~passed].T, s=50, color=ORANGE, marker='s', edgecolor='white', linewidth=1, label='Failed', zorder=3)
    ax.plot([], [], color=INK, linewidth=2, label='Learned boundary')

    ax.set(xlim=(-1.1, 1.3), ylim=(-1.0, 1.3), xticks=[-1, -.5, 0, .5, 1], yticks=[-1, -.5, 0, .5, 1])
    ax.set_xlabel('Test 1 score', color=INK_2)
    ax.set_ylabel('Test 2 score', color=INK_2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, labelcolor=INK_2,
              handletextpad=0.4, columnspacing=1.6)


def draw_digits(area):
    X, y = load_matdata(sample('ex3data1.mat'))
    y = PolyFeatures.zeroalign(y.astype(int))
    order = np.random.RandomState(0).permutation(len(y))
    train, test = order[:4000], order[4000:]
    model = Logistic(num_of_labels=10, max_iter=50)
    model.train(X[train], y[train], lambda_r=0.1)

    # the first unseen samples in random order, not a hand-picked set
    shown = test[:area.nrows * area.ncols]
    guesses = model.predict(X[shown]).ravel()
    # the course data stores digit d as label d, and zero as label 10
    digit = lambda label: (label + 1) % 10
    for ax, image, guess, truth in zip(area.subplots().ravel(), X[shown], guesses, y[shown].ravel()):
        ax.imshow(image.reshape(20, 20, order='F'), cmap='gray_r')
        ax.set_axis_off()
        if guess == truth:
            ax.set_title(str(digit(guess)), fontsize=11, color=INK, pad=3)
        else:
            ax.set_title('\u2717 {}, is {}'.format(digit(guess), digit(truth)), fontsize=11,
                         fontweight='bold', color=INK, pad=3)
    print('{} of {} shown digits are correct'.format(np.sum(guesses == y[shown].ravel()), len(shown)))


def main():
    fig = plt.figure(figsize=(12, 5.8), facecolor='white')
    heading(fig, 0.055, 'Logistic regression learns a curved boundary', 'Microchip quality tests, degree-6 polynomial features')
    draw_boundary(fig.add_axes([0.055, 0.17, 0.40, 0.68]))
    heading(fig, 0.53, 'Handwritten digits it has never seen', 'The guess is above each digit. \u2717 marks a mistake')
    draw_digits(fig.add_gridspec(4, 6, left=0.53, right=0.98, top=0.82, bottom=0.03, hspace=0.38, wspace=0.15))
    fig.savefig(os.path.join(HERE, 'results.png'), dpi=130)


if __name__ == '__main__':
    main()
