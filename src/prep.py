import numpy as np

def prep(imgs):
    x = imgs.reshape(len(imgs), -1)
    return x.astype(np.float32) / 255.0