def batch(x, y, size, rng):
    ids = rng.permutation(len(x))

    for i in range(0, len(x), size):
        part = ids[i:i + size]
        yield x[part], y[part]