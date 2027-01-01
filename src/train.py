import numpy as np

from src.batch import batch
from src.eval  import score

from src.layer import Softmax
from src.loss  import ce, grad
from src.optim import sgd

def train(layer, x, y, epochs=5, size=128, lr=0.01):
    soft = Softmax()
    rng  = np.random.default_rng(42)

    for epoch in range(epochs + 1):
        loss, acc = score(layer, x, y)
        print(f"{epoch:2d} epoch | 손실 {loss:.4f} | 학습 정확도 {acc:.1%}")

        if epoch == epochs: break

        for xb, yb in batch(x, y, size, rng):
            z    = layer.forward(xb)
            prob = soft .forward(z)

            g = grad(prob, yb)
            layer.backward(g)
            sgd(layer, lr)