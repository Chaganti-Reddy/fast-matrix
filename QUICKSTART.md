# Quick Start Guide

## Installation

### Step 1: Prerequisites

Install Rust:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env
```

Ensure Python 3.8+ is installed:

```bash
python3 --version
```

### Step 2: Clone and Setup

```bash
git clone https://github.com/Chaganti-Reddy/fast-matrix.git
cd fast-matrix
chmod +x setup.sh
./setup.sh
```

The setup script will:

- Create a Python virtual environment
- Install dependencies
- Build the library in release mode

### Step 3: Test Installation

```bash
source venv/bin/activate
python -c "import fast_matrix; print('fast-matrix installed successfully!')"
```

## First Example

Create a file `test.py`:

```python
import fast_matrix as fm
import numpy as np
import time

# Create 2000x2000 random matrices
A = np.random.rand(2000, 2000)
B = np.random.rand(2000, 2000)

# Convert to fast-matrix
A_fm = fm.PyMatrix.from_array(A)
B_fm = fm.PyMatrix.from_array(B)

# Benchmark NumPy
start = time.time()
C_np = A @ B
numpy_time = time.time() - start

# Benchmark fast-matrix
start = time.time()
C_fm = A_fm.matmul_parallel(B_fm)
fm_time = time.time() - start

print(f"NumPy: {numpy_time:.3f}s")
print(f"fast-matrix: {fm_time:.3f}s")
print(f"Speedup: {numpy_time/fm_time:.1f}x")
```

Run it:

```bash
python test.py
```

Expected output:

```txt
NumPy: 1.234s
fast-matrix: 0.156s
Speedup: 7.9x
```

## Run Examples

```bash
python examples/demo.py
```

## Common Operations

### Matrix Multiplication

```python
import fast_matrix as fm
import numpy as np

A = fm.PyMatrix.from_array(np.random.rand(1000, 1000))
B = fm.PyMatrix.from_array(np.random.rand(1000, 1000))
C = A @ B  # or A.matmul_parallel(B)
```

### LU Decomposition

```python
A = fm.PyMatrix.from_array(np.random.rand(500, 500))
L, U = A.lu_decomposition()
```

### Eigenvalues

```python
A = fm.PyMatrix.from_array(np.random.rand(300, 300))
eigenvalue, eigenvector = A.largest_eigenvalue()
```

### Batch Operations

```python
weights = fm.PyMatrix.random(100, 50)
batches = [fm.PyMatrix.random(1000, 100) for _ in range(10)]
results = weights.transpose().batch_multiply(batches)
```

## Performance Tips

1. **Use parallel operations** for matrices larger than 1000x1000
2. **Keep data in fast-matrix format** - avoid converting back and forth to NumPy
3. **Batch operations** when processing multiple matrices
4. **Profile your code** to find bottlenecks

## Troubleshooting

### "maturin: command not found"

```bash
pip install maturin
```

### "error: linker 'cc' not found"

```bash
# Ubuntu/Debian
sudo apt-get install build-essential

# macOS
xcode-select --install
```

### Import error

```bash
# Rebuild in release mode
maturin develop --release
```

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Check out [examples/demo.py](examples/demo.py) for comprehensive examples
- Run benchmarks: `cargo bench`
- Run tests: `cargo test`

## Support

- GitHub Issues: https://github.com/Chaganti-Reddy/fast-matrix/issues
- Documentation: See README.md
