import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def hard_limit(v: int):
    return 0 if v < 0 else 1

def train(X,d,lr=1, max_epoch=100, w_override=None, peek_inside_epoch=False):
    rng = np.random.default_rng(666)  # fix seed
    (n_samples, n_features) = X.shape # 4 * 2

    if w_override:
        w = w_override
    else:
        w = rng.random(n_features)

    b = 0  # does it make sense to put b into the matrix? I don't think so

    err_per_epoch = []
    w_per_epoch = []
    b_per_epoch = []
    for epoch in range(max_epoch):
        err = 0
        for i in range(n_samples):
            sample = X[i] # i-th row
            d_target = d[i]
            v = np.dot(sample, w) + b
            d_calculated = hard_limit(v)
            e = d_target - d_calculated

            if e != 0:
                w = w + lr*e*sample
                b = b + lr*e
                err = err + 1
                if peek_inside_epoch:
                    print(f"train: {w=}, {b=}")

        print(f"{epoch=}, {err=}")

        if err == 0 or epoch == max_epoch - 1:
            return (w, b, w_per_epoch, b_per_epoch, err_per_epoch) # latest weights + bias & log
        else:
            err_per_epoch.append((epoch, err))
            w_per_epoch.append((epoch, w))
            b_per_epoch.append((epoch, b))

def plot_weights_bias_trace(title, w_per_epoch, b_per_epoch, set_axes_lim=True):
    rng = np.random.default_rng(666) # fix seed

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')

    prev = None # handling for the 1st point

    for ((epoch, (w1, w2)), (_, b)) in zip(w_per_epoch, b_per_epoch):
        print(f"{w1=}, {w2=}, {b=}")


        if prev is not None:
            color = rng.random(3)
            ax.scatter(w1, w2, b, color, label=f"epoch {epoch}")
            px, py, pz = prev
            dx, dy, dz = (w1 - px), (w2 - py), (b - pz)
            ax.quiver(px, py, pz, dx, dy, dz,
                      arrow_length_ratio=0.15, color='g', linewidth=1.5)
        else:
            ax.scatter(w1, w2, b, color='b', label=f"epoch {epoch}")
        prev = (w1, w2, b)

    if set_axes_lim:
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        ax.set_zlim(-5, 5)

        plt.xlim(-5, 5)
        plt.ylim(-5, 5)

    ax.set_xlabel("w1")
    ax.set_ylabel("w2")
    ax.set_zlabel("b")


    plt.title(f"{title}\nTrace of weights and bias in 3D space")
    plt.legend()
    plt.show()

def plot_all_lines(title, w_per_epoch, b_per_epoch, X, d):
    rng = np.random.default_rng(666) # fix seed

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111)

    # draw the 4 points to be separated based on d
    for i in range(4):
        (x, y) = X[i]
        type = d[i]
        print(f"{(x, y)=}, {type=}")
        if type == 0:
            ax.scatter(x, y, color="r", marker="o")
        else:
            ax.scatter(x, y, color="r", marker="^")


    for ((epoch, (w1, w2)), (_, b)) in zip(w_per_epoch, b_per_epoch):
        print(f"{w1=}, {w2=}, {b=}")

        x1 = np.arange(-5, 5)
        x2 = -1 * (x1 * w1 + b) / w2


        color = rng.random(3)
        ax.plot(x1, x2, color=color, linewidth=2, label=f"epoch {epoch}")

    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)

    ax.set_xlabel("w1")
    ax.set_ylabel("w2")

    plt.xlim(-5, 5)
    plt.ylim(-5, 5)
    plt.title(f"{title}\nLines in all training epochs")
    plt.legend()
    plt.show()


def plot_weights_bias_trace_comp(title, w_per_epoch, b_per_epoch, set_axes_lim=True):
    rng = np.random.default_rng(666) # fix seed

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111)

    prev = None # handling for the 1st point

    for ((epoch, (w1)), (_, b)) in zip(w_per_epoch, b_per_epoch):
        print(f"{w1=}, {b=}")


        if prev is not None:
            color = rng.random(3)
            ax.scatter(w1, b, color=color, label=f"epoch {epoch}")
        else:
            ax.scatter(w1, b, color='b', label=f"epoch {epoch}")
        prev = (w1, b)

    if set_axes_lim:
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)

        plt.xlim(-5, 5)
        plt.ylim(-5, 5)

    ax.set_xlabel("w")
    ax.set_ylabel("b")


    plt.title(f"{title}\nTrace of weights and bias in 3D space")
    plt.legend()
    plt.show()

def plot_all_lines_comp(title, w_per_epoch, b_per_epoch, X, d):
    rng = np.random.default_rng(666) # fix seed

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111)

    # draw the 4 points to be separated based on d
    for i in range(2):
        (x) = X[i]
        y = d[i]
        print(f"{x=}, {y=}")
        if y == 0:
            ax.scatter(x, y, color="r", marker="o")
        else:
            ax.scatter(x, y, color="r", marker="^")


    for ((epoch, (w1)), (_, b)) in zip(w_per_epoch, b_per_epoch):
        print(f"{w1=}, {b=}")

        x1 = np.arange(-5, 5)
        y = -1 * (x1 * w1 + b)


        color = rng.random(3)
        ax.plot(x1, y, color=color, linewidth=2, label=f"epoch {epoch}")

    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    plt.xlim(-5, 5)
    plt.ylim(-5, 5)
    plt.title(f"{title}\nLines in all training epochs")
    plt.legend()
    plt.show()


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    # define params --> Xw + b == d
    # X: 4x2; w: 2x1; d: 4*1
    X = np.array([
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
    ])

    d_xor = np.array([0, 1, 1, 0])
    d_and = np.array([0, 0, 0, 1])
    d_nand = np.array([1, 1, 1, 0])
    d_or = np.array([0, 1, 1, 1])

    X_comp = np.array([
        [0],
        [1],
    ])

    d_comp = np.array([1, 0])

    title = "Q3 a) - COMP operation, lr=1"
    (w, b, w_per_epoch, b_per_epoch, err_per_epoch) = train(X_comp, d_comp)
    plot_weights_bias_trace_comp(title, w_per_epoch, b_per_epoch)
    plot_all_lines_comp(title, w_per_epoch, b_per_epoch, X_comp, d_comp)


    w_hardcoded = [1.2, 1.2]
    title = "Q3 a) - AND operation, lr=1"
    (w, b, w_per_epoch, b_per_epoch, err_per_epoch) = train(X, d_and, w_override=w_hardcoded)
    plot_weights_bias_trace(title, w_per_epoch, b_per_epoch)
    plot_all_lines(title, w_per_epoch, b_per_epoch, X, d_and)

    w_hardcoded = [2.1, -2.1]
    title = "Q3 a) - OR operation, lr=1"
    (w, b, w_per_epoch, b_per_epoch, err_per_epoch) = train(X, d_or, w_override=w_hardcoded)
    plot_weights_bias_trace(title, w_per_epoch, b_per_epoch)
    plot_all_lines(title, w_per_epoch, b_per_epoch, X, d_or)

    w_hardcoded = [2.1, -2.1]
    title = "Q3 a) - NAND operation, lr=1"
    (w, b, w_per_epoch, b_per_epoch, err_per_epoch) = train(X, d_nand, w_override=w_hardcoded)
    plot_weights_bias_trace(title, w_per_epoch, b_per_epoch)
    plot_all_lines(title, w_per_epoch, b_per_epoch, X, d_nand)

    w_hardcoded = [2.1, -2.1]
    title = "Q3 a) - NAND operation, lr=0.1"
    (w, b, w_per_epoch, b_per_epoch, err_per_epoch) = train(X, d_nand, w_override=w_hardcoded, lr=0.1)
    plot_weights_bias_trace(title, w_per_epoch, b_per_epoch)
    plot_all_lines(title, w_per_epoch, b_per_epoch, X, d_nand)

    w_hardcoded = [2.1, -2.1]
    title = "Q3 a) - NAND operation, lr=10"
    (w, b, w_per_epoch, b_per_epoch, err_per_epoch) = train(X, d_nand, w_override=w_hardcoded, lr=10)
    plot_weights_bias_trace(title, w_per_epoch, b_per_epoch, False)
    plot_all_lines(title, w_per_epoch, b_per_epoch, X, d_nand)

    w_hardcoded = [2.1, -2.1]
    title = "Q3 a) - NAND operation, lr=100"
    (w, b, w_per_epoch, b_per_epoch, err_per_epoch) = train(X, d_nand, w_override=w_hardcoded, lr=100)
    plot_weights_bias_trace(title, w_per_epoch, b_per_epoch, False)
    plot_all_lines(title, w_per_epoch, b_per_epoch, X, d_nand)

    w_hardcoded = [2.1, -2.1]
    title = "Q3 b) - XOR operation, lr=1"
    (w, b, w_per_epoch, b_per_epoch, err_per_epoch) = train(X, d_xor, w_override=w_hardcoded, lr=1, peek_inside_epoch=True)
    plot_weights_bias_trace(title, w_per_epoch, b_per_epoch, False)
    plot_all_lines(title, w_per_epoch, b_per_epoch, X, d_xor)
    pass