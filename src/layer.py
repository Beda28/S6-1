import numpy as np

class Linear:
    def __init__(self, n_in, n_out, seed=None):
        rng = np.random.default_rng(seed)
        self.w = rng.standard_normal((n_in, n_out)).astype(np.float32)
        self.b = np.zeros(n_out, dtype=np.float32)

    def forward(self, x):
        self.x = x
        return x @ self.w + self.b

    def backward(self, g):
        self.dw = self.x.T @ g
        self.db = g.sum(axis=0)

class Softmax:
    def forward(self, x):
        z = x - x.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims = True)