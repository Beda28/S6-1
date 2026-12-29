from data_set import down, load

from src.view import show

def main():
    down()
    images = load("train-images-idx3-ubyte.gz")
    show(images[2])

if __name__ == "__main__":
    main()