from data_set  import down, load, label
from src.view  import show
from src.prep  import prep
from src.layer import Linear, Softmax
from src.train import train

def main():
    down()

    images = load("train-images-idx3-ubyte.gz")
    labels = label("train-labels-idx1-ubyte.gz")
    x = prep(images)

    layer = Linear(784, 10, seed=42)

    i    = 76
    train(layer, x[i:i + 1], labels[i:i + 1])

    show(images[i], labels[i])

if __name__ == "__main__":
    main()