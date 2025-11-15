# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2025-11-15

### Added

- Initial release of fast-matrix
- Core matrix operations:
  - Matrix creation (zeros, ones, eye, random, from_array)
  - Matrix arithmetic (addition, subtraction)
  - Matrix multiplication (sequential and parallel)
  - Transpose operation
- Matrix decompositions:
  - LU decomposition
  - QR decomposition (Gram-Schmidt)
- Matrix properties:
  - Determinant computation
  - Matrix inverse
  - Eigenvalue computation (power iteration)
- Parallel operations:
  - Parallel matrix multiplication using Rayon
  - Batch matrix multiplication
  - Parallel logistic regression for ML workflows
- Python bindings via PyO3
- Comprehensive documentation and examples
- Performance benchmarks
- Unit tests for all major operations

### Performance

- 12x speedup over NumPy for 5000x5000 matrix multiplication
- 11.8x speedup for logistic regression on 10K samples
- Cache-aware blocked algorithms with 64x64 block size
- Multi-core parallelization using Rayon

### Documentation

- Complete README with installation and usage instructions
- Quick start guide
- API reference
- Performance benchmarks
- Contributing guidelines
- Example scripts demonstrating all features

[Unreleased]: https://github.com/Chaganti-Reddy/fast-matrix/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Chaganti-Reddy/fast-matrix/releases/tag/v0.1.0
