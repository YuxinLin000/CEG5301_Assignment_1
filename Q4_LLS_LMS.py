import numpy as np
import matplotlib.pyplot as plt

# 5 data points
# y = wx + b
X = np.array([
    [1, 0.5],
    [1, 1.5],
    [1, 3.0],
    [1, 4.0],
    [1, 5.0]
])

d = np.array([
    [8.0],
    [6.0],
    [5.0],
    [2.0],
    [0.5]
])

print(f"{X.shape=}")
print(f"{d.shape=}")

# LLS
# X = np.transpose(X)
X_T = np.transpose(X)
print(f"{X_T.shape=}")
X_T_X = np.matmul(X_T, X)
print(f"{X_T_X.shape=}")
X_T_X_inv = np.linalg.inv(X_T_X)
print(X_T_X_inv.shape)
X_T_X_inv_X_T = np.matmul(X_T_X_inv, np.transpose(X))
print(X_T_X_inv_X_T.shape)
w = X_T_X_inv_X_T_d = np.matmul(X_T_X_inv_X_T, d)
print(X_T_X_inv_X_T_d.shape)
# print(w)
print(f"w and b obtained using LLS: \n{w}")

def plot_line(title, w, X, d):
    rng = np.random.default_rng(666) # fix seed

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111)

    b = w[0][0]
    ww = w[1][0]

    # draw the 5 points to be separated based on d
    for i in range(5):
        (_, x) = X[i]
        dd = d[i]
        # print(f"{(x, dd)=}")
        ax.scatter(x, dd, color="r", marker="o")

    x_line = np.arange(-10, 10)
    y_line = ww * x_line + b

    color = rng.random(3)
    ax.plot(x_line, y_line, color=color, linewidth=2, label=f"fitted line: y={ww}x+{b}")

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    plt.title(f"{title}\nLLS Fitted Line")
    plt.legend()
    plt.show()

plot_line("Q4 a)", w, X, d)

# LMS Gradient Descent
def gd(lr=0.02, max_epoch=100):
    rng = np.random.default_rng(666)  # fix seed
    w = np.resize(rng.random(2), (2, 1))
    err_per_epoch = []
    w_per_epoch = []
    for epoch in range(max_epoch):
        y = np.matmul(X, w) # X: 5x2; w: 2x1 -> y: 5x1
        err = 1/2 * np.sum(np.square(d-y))
        g = -1 * np.matmul(X_T, (d - y))
        w = w - (lr *  g)
        err_per_epoch.append((epoch, err))
        w_per_epoch.append((epoch, w))

        pass
    return (w, w_per_epoch, err_per_epoch)

(w, w_per_epoch, err_per_epoch) = gd()
print(f"w and b obtained using LMS: \n{w}")

def plot_weights_bias_trace(title, w_per_epoch):
    rng = np.random.default_rng(666) # fix seed

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111)

    prev = None # handling for the 1st point

    for (epoch, w) in w_per_epoch:
        b = w[0][0]
        ww = w[1][0]
        print(f"{b=}, {ww=}")

        if prev is not None:
            color = rng.random(3)
            ax.scatter(ww, b, color=color, label=f"epoch {epoch}")
        else:
            ax.scatter(ww, b, color='b', label=f"epoch {epoch}")
        prev = (ww, b)

    # ax.set_xlim(-5, 5)
    # ax.set_ylim(-5, 5)
    # ax.set_zlim(-5, 5)

    ax.set_xlabel("w")
    ax.set_ylabel("b")

    # plt.xlim(-5, 5)
    # plt.ylim(-5, 5)
    plt.title(f"{title}\nTrace of w and b in 2D space")
    plt.legend()
    plt.show()

def plot_err_trace(title, err_per_epoch):

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111)

    prev = None # handling for the 1st point

    epochs = []
    errs = []
    for (epoch, err) in err_per_epoch:
        # print(f"{(epoch, err)=}")
        epochs.append(epoch)
        errs.append(err)
        # color = rng.random(3)


    ax.plot(epochs, errs)


    # ax.set_xlim(-5, 5)
    # ax.set_ylim(-5, 5)
    # ax.set_zlim(-5, 5)

    ax.set_xlabel("w")
    ax.set_ylabel("b")

    # plt.xlim(-5, 5)
    # plt.ylim(-5, 5)
    plt.title(f"{title}\nErr curve")
    plt.legend()
    plt.show()


plot_weights_bias_trace("Q4 b)", w_per_epoch)
plot_err_trace("Q4 b)", err_per_epoch)

(w, w_per_epoch, err_per_epoch) = gd(max_epoch=500)
print(f"w and b obtained using LMS (max_epoch=500): \n{w}")