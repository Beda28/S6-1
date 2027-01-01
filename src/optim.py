def sgd(layer, lr=0.01):
    layer.w -= lr * layer.dw
    layer.b -= lr * layer.db