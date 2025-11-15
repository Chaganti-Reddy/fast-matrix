# Contributing to fast-matrix

Thank you for your interest in contributing to fast-matrix! This document provides guidelines and instructions for contributing.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:

   ```bash
   git clone https://github.com/Chaganti-Reddy/fast-matrix.git
   cd fast-matrix
   ```

3. **Set up development environment**:

   ```bash
   ./setup.sh
   source venv/bin/activate || source venv/Scripts/activate
   ```

## Development Workflow

### 1. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

### 2. Make Your Changes

Follow these guidelines:

#### Rust Code

- Follow Rust naming conventions
- Add documentation comments (`///`) for public APIs
- Write tests for new functionality
- Run `cargo fmt` before committing
- Run `cargo clippy` and fix warnings

#### Python Code

- Follow PEP 8 style guide
- Add type hints where appropriate
- Write docstrings for public functions
- Add tests in `tests/` directory

### 3. Test Your Changes

```bash
# Run Rust tests
cargo test

# Run Python tests
pytest tests/ -v

# Run benchmarks
cargo bench

# Test examples
python examples/demo.py
```

### 4. Commit Your Changes

Use descriptive commit messages:

```bash
git add .
git commit -m "Add feature: description of what you added"
```

Good commit message examples:

- `Add QR decomposition with Givens rotations`
- `Fix memory leak in batch operations`
- `Improve performance of transpose operation`
- `Update documentation for eigenvalue computation`

### 5. Push and Create Pull Request

```bash
git push origin feature/your-feature-name
```

Then create a Pull Request on GitHub.

## Code Style

### Rust

```rust
// Use descriptive names
pub fn matrix_multiply(a: &Matrix, b: &Matrix) -> Result<Matrix>

// Add documentation
/// Computes the matrix product of two matrices using blocked algorithm.
///
/// # Arguments
/// * `other` - The matrix to multiply with
///
/// # Returns
/// The product matrix
///
/// # Errors
/// Returns error if dimensions are incompatible
pub fn matmul(&self, other: &Matrix) -> Result<Matrix>

// Use proper error handling
if self.cols != other.rows {
    return Err(MatrixError::DimensionMismatch(
        format!("Cannot multiply {}x{} with {}x{}", ...)
    ));
}
```

### Python

```python
def matrix_operation(matrix: np.ndarray, param: float) -> np.ndarray:
    """
    Perform operation on matrix.
    
    Args:
        matrix: Input matrix as NumPy array
        param: Operation parameter
        
    Returns:
        Result matrix as NumPy array
        
    Raises:
        ValueError: If matrix dimensions are invalid
    """
    pass
```

## Testing Guidelines

### Rust Tests

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feature_name() {
        let input = Matrix::zeros(3, 3);
        let result = input.operation();
        assert!(result.is_ok());
    }
}
```

### Python Tests

```python
def test_feature_name():
    """Test description"""
    input_matrix = fm.PyMatrix.zeros(3, 3)
    result = input_matrix.operation()
    assert result.shape() == (3, 3)
```

## Performance Considerations

When adding new features:

1. **Benchmark your changes**:

   ```bash
   cargo bench
   ```

2. **Compare with baseline**:
   - Run benchmarks before and after changes
   - Ensure no performance regression
   - Document any improvements

3. **Consider parallelization**:
   - Use Rayon for data parallelism
   - Only parallelize when beneficial (overhead vs. speedup)

4. **Optimize for cache**:
   - Use blocked algorithms for large matrices
   - Consider memory access patterns

## Documentation

### Code Documentation

- Add `///` comments for all public Rust functions
- Add docstrings for all public Python functions
- Include examples in documentation when helpful

### README Updates

Update README.md if you:

- Add new features
- Change API
- Add new dependencies
- Improve performance significantly

## Pull Request Process

1. **Ensure all tests pass**
2. **Update documentation** if needed
3. **Add entry to CHANGELOG.md** (if applicable)
4. **Fill out PR template** completely
5. **Request review** from maintainers

### PR Title Format

- `Feature: Add support for X`
- `Fix: Resolve issue with Y`
- `Perf: Optimize Z operation`
- `Docs: Update documentation for W`
- `Test: Add tests for V`

### PR Description Should Include

- What changes were made
- Why the changes were needed
- How to test the changes
- Any breaking changes
- Performance impact (if applicable)

## Reporting Bugs

Use GitHub Issues with:

- Clear, descriptive title
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python version, Rust version)
- Code sample demonstrating the issue

Example:

```txt
Title: Matrix multiplication fails for large matrices

Description:
When multiplying matrices larger than 10000x10000, the operation fails with:
[error message]

Steps to reproduce:
1. Create two 10000x10000 matrices
2. Call matmul_parallel
3. Observe error

Environment:
- OS: Ubuntu 22.04
- Python: 3.11
- Rust: 1.75
- fast-matrix: 0.1.0
```

## Feature Requests

When requesting features:

- Describe the use case
- Explain why it's needed
- Provide example of desired API
- Note any performance requirements

## Code Review

Maintainers will review PRs for:

- Correctness
- Performance
- Code quality
- Documentation
- Tests
- Breaking changes

Be responsive to feedback and questions.

## Performance Benchmarks

When claiming performance improvements:

1. Provide before/after benchmarks
2. Test on multiple matrix sizes
3. Include hardware specs
4. Compare with NumPy when relevant

Example:

```md
Matrix Multiplication (5000x5000):
- Before: 1.2s
- After: 0.8s
- Improvement: 1.5x

Hardware: Intel i7-9700K, 32GB RAM
```

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

- Open an issue for questions
- Tag with `question` label
- Maintainers will respond

## Thank You

Your contributions help make fast-matrix better for everyone!
