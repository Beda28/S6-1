from data_set  import down, load, label
from src.view  import show
from src.prep  import prep
from src.layer import Linear

def main():
    down()

    images = load("train-images-idx3-ubyte.gz")
    labels = label("train-labels-idx1-ubyte.gz")
    x = prep(images)

    layer = Linear(784, 10, seed=42)

    i = 76
    z = layer.forward(x[i:i + 1])
    p = z.argmax(axis=1)[0]

    print("입력 형태:", x[i:i + 1].shape)
    print("점수 형태:", z.shape)
    print("0~9 점수:", z[0].round(3))
    print("예측:", p)
    print("정답:", labels[i])

    show(images[i], labels[i])

if __name__ == "__main__":
    main()