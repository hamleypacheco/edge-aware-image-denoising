# Edge-Aware Image Denoising with a Frozen Guide

## Overview

This project explores the application of linear algebra, numerical methods, and image processing to reduce Gaussian noise while preserving image edges.

A weighted graph Laplacian is constructed using neighboring pixel intensities to formulate a sparse linear system. The Jacobi and Gauss-Seidel iterative methods are implemented and compared in terms of convergence, computational performance, and numerical accuracy.

This project was developed collaboratively as part of Linear Algebra II (MAS 4107) at Florida International University.

[Technical Report](Project2_With_Experimental_Addendum.pdf) | [Final Presentation](Edge_Aware_Denoising_Final_Presentation.pptx)

## Key Results

| Metric | Result |
|---|---:|
| Original Noisy Image MSE | 0.006650 |
| Lowest Synthetic Reconstruction MSE | 0.001514 |
| Reduction in Mean Squared Error | 77.2% |
| Jacobi Iterations | 52 |
| Gauss-Seidel Iterations | 28 |
| Reduction in Iterations | 46.15% |
| Convergence Tolerance | 1 × 10⁻⁸ |

The MSE reduction and iteration comparison were obtained from separate experimental configurations.

## Technologies Used

- Python
- NumPy
- SciPy
- Matplotlib
- Pillow

## Mathematical Methodology

### 1. Image Representation and Noise Generation

Grayscale images are represented as matrices containing pixel intensities between 0 and 1.

Gaussian noise with a standard deviation of 0.08 is added to the original image. Pixel intensities are then clipped to the interval [0, 1].

A fixed random seed of 4107 is used for reproducibility.

### 2. Weighted Graph Laplacian

Each pixel is represented as a vertex in a graph connected to its horizontal and vertical neighbors.

Edge weights are determined by the intensity differences between neighboring pixels.

Pixels with similar intensities receive larger weights, encouraging smoothing, while pixels with significantly different intensities receive smaller weights, helping preserve image boundaries.

The weights remain fixed throughout the denoising process, forming a frozen guide.

### 3. Sparse Matrix Construction

The denoising problem is formulated as a linear system:

**(I + τL)u = f**

Where:

- **I** is the identity matrix.
- **τ** controls the strength of smoothing.
- **L** is the weighted graph Laplacian.
- **u** represents the reconstructed image.
- **f** represents the noisy input image.

The coefficient matrix is constructed using Coordinate (COO) format and converted to Compressed Sparse Row (CSR) format for efficient numerical operations.

### 4. Iterative Numerical Solvers

Two iterative methods are implemented to solve the resulting sparse linear system.

**Jacobi Method**

Each component is updated using values from the previous iteration.

**Gauss-Seidel Method**

Each component is updated using the most recently available values within the current iteration.

Both methods are evaluated using the infinity norm of the residual, with a convergence tolerance of 1 × 10⁻⁸.

## Experimental Results

### Image Denoising

![Image Denoising Results](denoising.png)

The following results were obtained using a 16 × 16 synthetic image with τ = 1.

| Configuration | Mean Squared Error |
|---|---:|
| Noisy Image | 0.006650 |
| σ = 0.05 | 0.005943 |
| σ = 0.10 | 0.003763 |
| σ = 0.20 | 0.001514 |

The lowest reconstruction error was achieved at σ = 0.20, resulting in a 77.2% reduction in mean squared error relative to the noisy input.

### Convergence Analysis

![Solver Convergence](convergence.png)

The following comparison was conducted using a 16 × 16 image with τ = 1 and σ = 0.10.

| Method | Iterations | Final Residual |
|---|---:|---:|
| Jacobi | 52 | 9.813 × 10⁻⁹ |
| Gauss-Seidel | 28 | 6.415 × 10⁻⁹ |

Gauss-Seidel required approximately 46.15% fewer iterations than Jacobi to satisfy the same convergence tolerance.

Although Gauss-Seidel required fewer iterations, Jacobi achieved a shorter execution time in the tested implementation.

### Sparse Matrix Structure

![Sparsity Pattern](sparsity.png)

The sparsity pattern illustrates the structure of the coefficient matrix generated from an 8 × 8 image.

Each pixel interacts only with its immediate horizontal and vertical neighbors, resulting in a sparse 64 × 64 coefficient matrix.

### Additional Image Experiments

Additional experiments were conducted using images with dimensions of 617 × 680 and 1200 × 1200 pixels.

Different values of τ and σ were evaluated to investigate:

- Noise reduction
- Edge preservation
- Computational scalability
- Convergence behavior
- Reconstruction accuracy

These experiments used a fixed budget of 100 Jacobi iterations. Configurations that did not reach the convergence tolerance were evaluated as intermediate approximations.

Detailed experimental results are included in the technical report.

## Repository Structure

| File | Description |
|---|---|
| `project_2.py` | Sparse matrix construction and iterative solver implementations |
| `testing.py` | Numerical validation, solver comparisons, and visualizations |
| `experiments.py` | Additional image denoising experiments |
| `gimmick.jpeg` | Experimental input image |
| `semiramis.jpg` | Experimental input image |
| `denoising.png` | Image reconstruction comparison |
| `convergence.png` | Solver residual histories |
| `sparsity.png` | Sparse matrix visualization |
| `Project2_With_Experimental_Addendum.pdf` | Technical report and experimental findings |
| `Edge_Aware_Denoising_Final_Presentation.pptx` | Final project presentation |
| `requirements.txt` | Python dependencies |

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/hamleypacheco/edge-aware-image-denoising.git
cd edge-aware-image-denoising
```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Run Numerical Tests

```bash
python testing.py
```

This script performs numerical validation, compares iterative solvers, and generates the sparsity pattern, convergence plots, and image denoising visualizations.

### 4. Run Additional Experiments

```bash
python experiments.py
```

This script evaluates different parameter configurations using larger input images and generates additional visualizations.

Ensure both input images are located in the same directory as the Python scripts.

## Limitations

- Reconstruction quality depends on the selection of smoothing parameters.
- Larger images require additional computational resources.
- A fixed iteration budget may prevent convergence for certain parameter configurations.
- Mean squared error does not fully capture perceptual image quality.
- Gaussian noise does not represent every type of real-world image degradation.

## Contributors

### Hamley Pacheco

- Implemented the Gauss-Seidel iterative solver.
- Analyzed numerical results, convergence behavior, execution time, and reconstruction accuracy.
- Compared the performance of Jacobi and Gauss-Seidel iterative methods.
- Presented the mathematical foundations of image denoising, diffusion, sparse matrices, and weighted graph Laplacians.
- Presented the Gauss-Seidel methodology and comparative solver results.

### Michael Ortega

- Implemented the Jacobi iterative solver.
- Developed the sparse matrix construction algorithm.
- Conducted additional image denoising experiments using real-world images.
- Presented the Jacobi implementation and sparse matrix construction process.
- Presented experimental findings, computational scalability, and the limitations of processing larger images.

## Academic Information

Florida International University  
MAS 4107 - Linear Algebra II  
Fall 2026
