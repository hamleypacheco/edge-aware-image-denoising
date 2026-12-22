import numpy as np
import scipy as sp
import math as m
import matplotlib.pyplot as plt

def make_images(n, plot=False):
    C = np.full((n, n), 0.2)

    start = m.ceil(n / 4 - 0.5)
    end = m.floor(3 * n / 4 - 0.5) + 1

    C[start:end, start:end] = 0.8

    rng = np.random.default_rng(4107)
    F = np.clip(C + 0.08 * rng.standard_normal((n, n)), 0, 1)

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4),
                                 constrained_layout=True)

        axes[0].imshow(C, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Clean Image")

        picture = axes[1].imshow(F, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Corrupted Image")

        fig.colorbar(picture, ax=axes.tolist(),
                     label="Pixel intensity")

        plt.show()

    return C, F

def sparse (M,sig,T):
    r = []
    c = []
    d = []
    for j in range(M.size):
        r.append(j)
        c.append(j)
        d.append(1)
    def weight(k,l,s):
        w = m.exp(-(((k-l)/s)**2))
        return w
    Mt = M.flatten()
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            p = i * M.shape[1] + j
            if j < (M.shape[1] - 1):
                q = p + 1
                t = T * weight(Mt[p],Mt[q],sig)
                r.extend([p, q, p, q])
                c.extend([p, q, q, p])
                d.extend([t, t, -t, -t])
            if i < (M.shape[0] - 1):
                q = p + M.shape[1]
                t = T * weight(Mt[p], Mt[q], sig)
                r.extend([p, q, p, q])
                c.extend([p, q, q, p])
                d.extend([t, t, -t, -t])
    s = sp.sparse.coo_matrix((d,(r,c)), shape =(M.size,M.size))
    s = s.tocsr()
    return s

def sparse_check(A, b, tau):
    print("Matrix dimensions:", A.shape)
    print("Vector dimensions:", b.shape)
    print()
    print("Symmetric:", np.allclose((A - A.T).data, 0))
    ones = np.ones(A.shape[0])
    print("Row sums equal 1:", np.allclose(A @ ones, ones))
    A_coo = A.tocoo()
    weights = -A_coo.data[A_coo.row != A_coo.col] / tau
    print("Valid weights:", np.all((weights > 0) & (weights <= 1)))
    row_counts = np.diff(A.indptr)
    print("Maximum entries per row:", np.max(row_counts))
    print("At most five entries per row:", np.all(row_counts <= 5))
    print()


def diagonal_check(A):
    D = A.diagonal()
    D_sparse = sp.sparse.diags(D, format="csr")
    D_inv = 1 / D

    print("All diagonal entries positive:", np.all(D > 0))
    print()
    print("Diagonal entries:", D)
    print()
    print("Inverse diagonal entries:", D_inv)
    print()

    return D_sparse, D_inv

def solveJacobi(a,v,tol = 1e-8, maxiter = 100):
    conv = False
    iterations = 0
    d_inv = 1 / a.diagonal()
    u = np.zeros(len(v))
    r = np.linalg.norm(v - (a @ u), ord=np.inf)
    res = [float(r)]
    if r <= tol:
        conv = True
        return u, iterations, r, conv, res
    for k in range(maxiter):
        u = u + d_inv * (v-(a @ u))
        iterations += 1
        r = np.linalg.norm(v - (a @ u), ord=np.inf)
        res.append(float(r))
        if r <= tol:
            conv = True
            break
    return u, iterations, r, conv, res


def GaussSeidel(a,v,tol = 1e-8, maxiter = 100):
    u = np.zeros(len(v))
    B = sp.sparse.tril(a, k=0, format="csc")
    U = sp.sparse.triu(a, k=1, format="csr")
    r = np.linalg.norm(v - (a @ u), ord=np.inf)
    res = [float(r)]
    iterations = 0

    while r > tol and iterations < maxiter:
        c = v - (U @ u)
        u = sp.sparse.linalg.spsolve_triangular(B,c, lower = True)
        iterations += 1
        r = np.linalg.norm(v - (a @ u), ord=np.inf)
        res.append(float(r))

    return u, iterations, r, r <= tol, res

