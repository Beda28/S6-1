from data_set  import down, load, label
from src.view  import show
from src.prep  import prep
from src.layer import Linear, Softmax
from src.train import train
from src.eval  import score

def main():
    down()

    images = load("train-images-idx3-ubyte.gz")
    labels = label("train-labels-idx1-ubyte.gz")
    x = prep(images)

    layer = Linear(784, 10, seed=42)

    train(layer, x, labels, epochs=15, lr=0.05)

    tx = prep(load("t10k-images-idx3-ubyte.gz"))
    ty = label("t10k-labels-idx1-ubyte.gz")

    loss, acc = score(layer, tx, ty)
    print(f"테스트 | 손실 {loss:.4f} | 정확도 {acc:.1%}")

    # i    = 120
    # show(images[i], labels[i])

if __name__ == "__main__":
    main()