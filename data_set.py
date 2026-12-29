from pathlib        import Path
from urllib.request import urlretrieve

import gzip
import struct
import numpy as np

BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DATA = Path(__file__).resolve().parent / "data" / "mnist"
FILE = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz"
]

def down():
    DATA.mkdir(parents=True, exist_ok=True)

    for filename in FILE:
        path = DATA / filename

        if not path.exists(): urlretrieve(BASE + filename, path)

        print(f"{filename} - {path.stat().st_size:,} bytes")

def load(filename):
    with gzip.open(DATA / filename, "rb") as f:
        header = f.read(16)
        magic, count, rows, cols = struct.unpack(">IIII", header)

        if magic != 2051: raise ValueError("MNIST 이미지 파일이 아닙니다.")

        pixels = np.frombuffer(f.read(), dtype=np.uint8)

    return pixels.reshape(count, rows, cols)

def label(filename):
    with gzip.open(DATA / filename, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))

        if magic != 2049: raise ValueError("MNIST 정답 파일이 아닙니다.")
        y = np.frombuffer(f.read(), dtype=np.uint8)

    if len(y) != count: raise ValueError("헤더와 실제 정답 개수가 다릅니다.")
    return y