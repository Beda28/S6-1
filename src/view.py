import matplotlib.pyplot as plt

def show(img):
    plt.figure(figsize=(4, 4))
    plt.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    plt.axis("off")
    plt.show()