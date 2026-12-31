from data_set  import down, load, label
from src.view  import show
from src.prep  import prep
from src.layer import Linear, Softmax
from src.loss  import ce

def main():
    down()

    images = load("train-images-idx3-ubyte.gz")
    labels = label("train-labels-idx1-ubyte.gz")
    x = prep(images)

    layer = Linear(784, 10, seed=42)
    soft  = Softmax()

    i    = 76
    z    = layer.forward(x[i:i + 1])
    prob = soft.forward(z)
    p    = prob.argmax(axis=1)[0]
    loss = ce(z, labels[i:i + 1])

    print("0~9 점수:", z[0].round(3))
    print("0~9 확률(%):", (prob[0] * 100).round(2))
    print("확률 합:", prob[0].sum())
    print("예측:", p)
    print("정답:", labels[i])

    print("정답 확률:", f"{prob[0, labels[i]]:.8f}")
    print("손실:", f"{loss:.4f}")

    show(images[i], labels[i])

if __name__ == "__main__":
    main()