"""
models.py
---------
Two linear regression models written from scratch with NumPy only.

Hypothesis (both models):     h(x) = theta^T x        (x[0] = 1 is the bias term)
Cost function (both models):  J(theta) = 1/(2m) * sum_i (h(x_i) - y_i)^2

1) LeastSquaresRegression - closed form, the Normal Equation:
       theta = (X^T X)^(-1) X^T y
   With safe=True (default) the system (X^T X) theta = X^T y is solved directly, and if
   X^T X is singular or nearly singular (condition number > 1e10) the Moore-Penrose
   pseudo-inverse is used instead. safe=False computes the plain inverse, which is
   kept only to demonstrate what goes wrong on a singular matrix (Experiment 6).

2) GradientDescentRegression - iterative, batch gradient descent:
       gradient = (1/m) * X^T (X theta - y)
       theta   := theta - alpha * gradient
   Stops when the gradient norm falls below tol, or after n_iters iterations,
   or when the cost explodes (learning rate too large).
"""

import time
import numpy as np

COND_LIMIT = 1e10


class LeastSquaresRegression:
    def __init__(self, safe=True):
        self.safe = safe
        self.theta = None
        self.fit_time = None
        self.condition_number = None
        self.used_pinv = False

    def fit(self, X, y):
        start = time.perf_counter()
        A = X.T @ X
        b = X.T @ y
        self.condition_number = np.linalg.cond(A)
        self.used_pinv = False
        if not self.safe:
            self.theta = np.linalg.inv(A) @ b            # naive: breaks if A is singular
        elif self.condition_number > COND_LIMIT:
            self.theta = np.linalg.pinv(A) @ b           # singular: minimum-norm solution
            self.used_pinv = True
        else:
            self.theta = np.linalg.solve(A, b)
        self.fit_time = time.perf_counter() - start
        return self

    def predict(self, X):
        return X @ self.theta


class GradientDescentRegression:
    """
    Parameters
    ----------
    learning_rate : step size alpha
    n_iters       : maximum number of iterations
    tol           : stop when ||gradient|| < tol  (tol=0 -> always run n_iters)
    """

    def __init__(self, learning_rate=0.1, n_iters=5000, tol=1e-6):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.tol = tol
        self.theta = None
        self.cost_history = []
        self.theta_history = []
        self.n_iters_run = 0
        self.diverged = False
        self.fit_time = None

    @staticmethod
    def cost(X, y, theta):
        residual = X @ theta - y
        return (residual @ residual) / (2 * len(y))

    def fit(self, X, y, record_theta=False):
        start = time.perf_counter()
        m, n = X.shape
        self.theta = np.zeros(n)
        self.cost_history = [self.cost(X, y, self.theta)]
        self.theta_history = [self.theta.copy()] if record_theta else []
        self.diverged = False

        it = 0
        for it in range(1, self.n_iters + 1):
            residual = X @ self.theta - y
            gradient = (X.T @ residual) / m
            if self.tol > 0 and np.linalg.norm(gradient) < self.tol:
                it -= 1                                   # converged before this step
                break
            self.theta = self.theta - self.learning_rate * gradient
            J = self.cost(X, y, self.theta)
            self.cost_history.append(J)
            if record_theta:
                self.theta_history.append(self.theta.copy())
            if not np.isfinite(J) or J > 1e12:            # step too large -> cost explodes
                self.diverged = True
                break

        self.n_iters_run = it
        self.fit_time = time.perf_counter() - start
        return self

    def predict(self, X):
        return X @ self.theta
