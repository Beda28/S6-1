import numpy as np

def ce(z, y):
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -log_p[np.arange(len(y)), y].mean()

def grad(prob, y):
    g = prob.copy()
    g[np.arange(len(y)), y] -= 1
    return g / len(y)