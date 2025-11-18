import numpy as np
import fast_matrix as fm
import time

def benchmark_matrix_multiplication():
    """Benchmark matrix multiplication against NumPy"""
    sizes = [100, 500, 1000, 2000, 5000]
    
    print("=" * 70)
    print("Matrix Multiplication Benchmark: fast-matrix vs NumPy")
    print("=" * 70)
    print(f"{'Size':<10} {'NumPy (s)':<15} {'fast-matrix (s)':<20} {'Speedup':<10}")
    print("-" * 70)
    
    for size in sizes:
        # Create random matrices
        np_a = np.random.rand(size, size)
        np_b = np.random.rand(size, size)
        
        # NumPy benchmark
        start = time.perf_counter()
        np_result = np_a @ np_b
        numpy_time = time.perf_counter() - start
        
        # fast-matrix benchmark
        fm_a = fm.PyMatrix.from_array(np_a)
        fm_b = fm.PyMatrix.from_array(np_b)
        
        start = time.perf_counter()
        fm_result = fm_a.matmul_parallel(fm_b)
        fm_time = time.perf_counter() - start
        
        if fm_time < 1e-9:
            fm_time = 1e-9
            
        speedup = numpy_time / fm_time
        print(f"{size:<10} {numpy_time:<15.4f} {fm_time:<20.4f} {speedup:<10.2f}x")
    
    print("=" * 70)

def example_lu_decomposition():
    """Demonstrate LU decomposition"""
    print("\n" + "=" * 70)
    print("LU Decomposition Example")
    print("=" * 70)
    
    # Create a test matrix
    A = np.array([
        [4.0, 3.0, 2.0],
        [3.0, 4.0, 3.0],
        [2.0, 3.0, 4.0]
    ])
    
    print("\nOriginal matrix A:")
    print(A)
    
    # Perform LU decomposition
    fm_a = fm.PyMatrix.from_array(A)
    L, U = fm_a.lu_decomposition()
    
    L_np = L.to_numpy()
    U_np = U.to_numpy()
    
    print("\nL (Lower triangular):")
    print(L_np)
    
    print("\nU (Upper triangular):")
    print(U_np)
    
    print("\nReconstructed A (L @ U):")
    reconstructed = L_np @ U_np
    print(reconstructed)
    
    print("\nError (||A - L@U||):")
    print(np.linalg.norm(A - reconstructed))

def example_qr_decomposition():
    """Demonstrate QR decomposition"""
    print("\n" + "=" * 70)
    print("QR Decomposition Example")
    print("=" * 70)
    
    A = np.array([
        [12.0, -51.0, 4.0],
        [6.0, 167.0, -68.0],
        [-4.0, 24.0, -41.0]
    ])
    
    print("\nOriginal matrix A:")
    print(A)
    
    fm_a = fm.PyMatrix.from_array(A)
    Q, R = fm_a.qr_decomposition()
    
    Q_np = Q.to_numpy()
    R_np = R.to_numpy()
    
    print("\nQ (Orthogonal):")
    print(Q_np)
    
    print("\nR (Upper triangular):")
    print(R_np)
    
    print("\nReconstructed A (Q @ R):")
    reconstructed = Q_np @ R_np
    print(reconstructed)

def example_eigenvalue():
    """Demonstrate eigenvalue computation"""
    print("\n" + "=" * 70)
    print("Eigenvalue Computation Example")
    print("=" * 70)
    
    # Create a symmetric matrix (guaranteed real eigenvalues)
    A = np.array([
        [4.0, 1.0, 2.0],
        [1.0, 3.0, 1.0],
        [2.0, 1.0, 5.0]
    ])
    
    print("\nOriginal matrix A:")
    print(A)
    
    fm_a = fm.PyMatrix.from_array(A)
    eigenvalue, eigenvector = fm_a.largest_eigenvalue(1000)
    
    print(f"\nLargest eigenvalue: {eigenvalue:.6f}")
    print(f"Corresponding eigenvector: {eigenvector}")
    
    # Verify using NumPy
    np_eigenvalues, np_eigenvectors = np.linalg.eig(A)
    max_idx = np.argmax(np.abs(np_eigenvalues))
    
    print(f"\nNumPy largest eigenvalue: {np_eigenvalues[max_idx]:.6f}")
    print(f"NumPy eigenvector: {np_eigenvectors[:, max_idx]}")

def example_logistic_regression():
    """Demonstrate parallel logistic regression"""
    print("\n" + "=" * 70)
    print("Parallel Logistic Regression Example")
    print("=" * 70)
    
    # Generate synthetic dataset
    np.random.seed(42)
    n_samples = 10000
    n_features = 100
    batch_size = 1000
    
    print(f"\nDataset: {n_samples} samples, {n_features} features")
    print(f"Batch size: {batch_size}")
    
    X = np.random.randn(n_samples, n_features)
    true_weights = np.random.randn(n_features, 1)
    y = (X @ true_weights + np.random.randn(n_samples, 1) * 0.1 > 0).astype(float)
    
    # Initialize weights
    weights = fm.PyMatrix.from_array(np.random.randn(n_features, 1) * 0.01)
    
    # Create batches
    n_batches = n_samples // batch_size
    X_batches = [fm.PyMatrix.from_array(X[i*batch_size:(i+1)*batch_size]) 
                 for i in range(n_batches)]
    y_batches = [y[i*batch_size:(i+1)*batch_size].flatten().tolist() 
                 for i in range(n_batches)]
    
    # Training
    n_epochs = 10
    learning_rate = 0.01
    
    print(f"\nTraining for {n_epochs} epochs...")
    start = time.time()
    
    for epoch in range(n_epochs):
        weights = fm.logistic_regression_batch(
            X_batches, y_batches, weights, learning_rate
        )
        
        if (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch + 1}/{n_epochs} completed")
    
    training_time = time.time() - start
    print(f"\nTotal training time: {training_time:.2f} seconds")
    print(f"Time per epoch: {training_time/n_epochs:.2f} seconds")

def example_batch_operations():
    """Demonstrate batch matrix operations"""
    print("\n" + "=" * 70)
    print("Batch Matrix Operations Example")
    print("=" * 70)

    weights = fm.PyMatrix.from_array(np.random.randn(100, 50))
    data_matrices = [fm.PyMatrix.from_array(np.random.randn(100, 1000)) 
                     for _ in range(10)]
    
    print(f"\nWeight matrix: 100x50")
    print(f"Number of data matrices: {len(data_matrices)}")
    print(f"Each data matrix: 100x1000")
    
    start = time.perf_counter()
    results = weights.transpose().batch_multiply(data_matrices)
    batch_time = time.perf_counter() - start
    
    print(f"\nBatch multiplication completed in {batch_time:.4f} seconds")
    print(f"Output: {len(results)} matrices of shape {results[0].shape()}")

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("fast-matrix: High-Performance Matrix Operations Library")
    print("=" * 70)
    
    # Run all examples
    benchmark_matrix_multiplication()
    example_lu_decomposition()
    example_qr_decomposition()
    example_eigenvalue()
    example_logistic_regression()
    example_batch_operations()
    
    print("\n" + "=" * 70)
    print("All examples completed successfully!")
    print("=" * 70)
