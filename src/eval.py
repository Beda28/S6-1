from src.layer import Softmax
from src.loss  import ce

def score(layer, x, y):
    z    = layer.forward(x)
    prob = Softmax().forward(z)
    loss = ce(z, y)
    p    = prob.argmax(axis=1)
    acc  = (p == y).mean()

    return loss, acc