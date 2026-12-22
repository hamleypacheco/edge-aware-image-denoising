import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve
from time import perf_counter
from project_2 import sparse, solveJacobi, GaussSeidel, make_images, diagonal_check, sparse_check


# comparison to 2 x 2 weighted example from the project sheet

F_small = np.array([
    [0.20, 0.22],
    [0.80, 0.82]
])

A_small = sparse(F_small, 0.1, 1)

w_h = np.exp(-0.04)
w_v = np.exp(-36)

d = 1 + w_h + w_v

A_expected = np.array([
    [d,    -w_h, -w_v,  0  ],
    [-w_h,  d,    0,   -w_v],
    [-w_v,  0,    d,   -w_h],
    [0,    -w_v, -w_h,  d  ]
])

print("2 x 2 weighted example:")
print(np.allclose(A_small.toarray(), A_expected,
                  rtol=1e-12, atol=0))
print()

#==== Team 4 constant-diffusion comparison ====

F_constant = np.full((3, 3), 0.2)

A_constant = sparse(F_constant, 0.1, 1)

# Expected matrix from Team 4's worksheet
A_team4 = np.array([
    [ 3, -1,  0, -1,  0,  0,  0,  0,  0],
    [-1,  4, -1,  0, -1,  0,  0,  0,  0],
    [ 0, -1,  3,  0,  0, -1,  0,  0,  0],
    [-1,  0,  0,  4, -1,  0, -1,  0,  0],
    [ 0, -1,  0, -1,  5, -1,  0, -1,  0],
    [ 0,  0, -1,  0, -1,  4,  0,  0, -1],
    [ 0,  0,  0, -1,  0,  0,  3, -1,  0],
    [ 0,  0,  0,  0, -1,  0, -1,  4, -1],
    [ 0,  0,  0,  0,  0, -1,  0, -1,  3]
])

print("Team 4 comparison:")
print(np.allclose(A_constant.toarray(), A_team4))
print()

n = 8
tau = 1
sigma = 0.1
tol = 1e-8

C, F = make_images(n)
A = sparse(F, sigma, tau)
b = F.ravel()
direct = spsolve(A, b)

sparse_check(A, b, tau)

# Display sparsity pattern
plt.figure(figsize=(6, 6))
plt.spy(A, markersize=4)
plt.title("Sparsity Pattern (n = 8)")
plt.xlabel("Column")
plt.ylabel("Row")
plt.show()

D_sparse, D_inv = diagonal_check(A)

print()
print("Sparse diagonal matrix dimensions:", D_sparse.shape)
print()
print("Inverse diagonal vector dimensions:", D_inv.shape)
print()

print("Inverse diagonal check:",
      np.allclose(A.diagonal() * D_inv, 1))
print()

print("NumPy version:", np.__version__)
print("\n8 × 8 comparison (τ = 1, σ = 0.1)")
print("Method          Max absolute difference    Final residual")

methods = [("Jacobi", solveJacobi), ("Gauss-Seidel", GaussSeidel)]

for name, solve in methods:
    u, steps, residual, converged, history = solve(A, b, tol)
    assert converged, f"{name} did not converge in the 8 × 8 check."
    difference = np.max(np.abs(u - direct))
    print(f"{name:14}  {difference:23.3e}    {residual:.3e}")


# 16 × 16: build each system once and give it to both solvers.
n = 16
C, F = make_images(n)
b = F.ravel()
sigmas = [0.05, 0.1, 0.2]
outputs = {}
histories = {}

print("\n16 × 16 comparison")
print("Method          τ     σ     Budget  Iterations  Final residual  Seconds   Converged")

for tau in [1, 5]:
    for sigma in sigmas:
        A = sparse(F, sigma, tau)

        for budget in [100, 1000]:
            both_converged = True

            for name, solve in methods:
                start_time = perf_counter()
                u, steps, residual, converged, history = solve(A, b, tol, budget)
                seconds = perf_counter() - start_time

                print(f"{name:14}  {tau}  {sigma:5.2f}  {budget:7}  {steps:10}  "
                      f"{residual:14.3e}  {seconds:7.4f}   {converged}")

                if not converged:
                    both_converged = False

                if tau == 1 and sigma == 0.1:
                    histories[name] = history

                if tau == 1 and name == "Gauss-Seidel" and converged:
                    outputs[sigma] = u.reshape((n, n), order="C")

            # Only use the larger budget if a method missed tolerance.
            if both_converged:
                break

plt.figure(figsize=(7, 4))
plt.semilogy(histories["Jacobi"], label="Jacobi")
plt.semilogy(histories["Gauss-Seidel"], label="Gauss–Seidel")
plt.axhline(tol, color="gray", linestyle="--", label="Tolerance")
plt.xlabel("Iteration")
plt.ylabel("Infinity norm of residual")
plt.title("Residual histories (n = 16, τ = 1, σ = 0.1)")
plt.legend()
plt.show()

# Step 5: Visualize denoising results

images = [C, F, outputs[0.05], outputs[0.1], outputs[0.2]]
titles = ["Clean", "Noisy", "σ = 0.05", "σ = 0.1", "σ = 0.2"]

fig, axes = plt.subplots(1, 5, figsize=(11, 3), constrained_layout=True)

for i in range(5):
    picture = axes[i].imshow(images[i], cmap="gray", vmin=0, vmax=1,
                             interpolation="nearest")
    axes[i].set_title(titles[i])
    axes[i].axis("off")

fig.colorbar(picture, ax=axes.tolist(), label="Pixel intensity", shrink=0.7)
fig.suptitle("Denoising results at τ = 1 and n = 16")
plt.show()

# Start at 1 because image 0 is the clean reference itself.
print("Image       MSE")
for i in range(1, 5):
    mse = np.mean((images[i] - C) ** 2)
    print(titles[i], "   ", round(mse, 6))

