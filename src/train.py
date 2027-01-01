from src.layer import Softmax
from src.loss  import ce, grad
from src.optim import sgd

def train(layer, x, y, steps=20, lr=0.01):
    soft = Softmax()

    for step in range(steps + 1):
        z    = layer.forward(x)
        prob = soft .forward(z)

        if step % 2 == 0 or step == steps:
            loss = ce(z, y)
            p    = prob.argmax(axis=1)[0]
            print(f"{step:2d}회 | 손실 {loss:.4f} | 예측 {p} | 정답 {y[0]}")

        if step == steps: break

        g = grad(prob, y)
        layer.backward(g)
        sgd(layer, lr)