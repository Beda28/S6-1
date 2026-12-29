from data_set import down, load, label
from src.view import show

def main():
    down()
    images = load("train-images-idx3-ubyte.gz")
    labels = label("train-labels-idx1-ubyte.gz")

    print("정답 배열:", labels.shape)
    print("앞의 정답 5개:", labels[:5])

    i = 2
    show(images[i], labels[i])

if __name__ == "__main__":
    main()