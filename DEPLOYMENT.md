# Deployment Guide

This guide covers deploying fast-matrix to PyPI and using it in production.

## Prerequisites

- Maintained version of the code on GitHub
- PyPI account (https://pypi.org)
- TestPyPI account (https://test.pypi.org) for testing

## Building Wheels

### Local Build

```bash
# Build for current platform
maturin build --release

# Find wheel in target/wheels/
ls target/wheels/
```

### Multi-Platform Builds

Use GitHub Actions (already configured in `.github/workflows/ci.yml`):

```bash
# Trigger workflow by pushing a tag
git tag v0.1.0
git push origin v0.1.0
```

This builds wheels for:

- Linux (x86_64)
- macOS (x86_64, ARM64)
- Windows (x86_64)

## Publishing to PyPI

### 1. Test on TestPyPI First

```bash
# Install twine
pip install twine

# Upload to TestPyPI
twine upload --repository testpypi target/wheels/*

# Or use maturin
maturin publish --repository testpypi
```

Test installation:

```bash
pip install --index-url https://test.pypi.org/simple/ fast-matrix
```

### 2. Publish to PyPI

```bash
# Publish with maturin
maturin publish

# Or with twine
twine upload target/wheels/*
```

### 3. Verify Installation

```bash
pip install fast-matrix
python -c "import fast_matrix; print('Success!')"
```

## Versioning

Follow Semantic Versioning (semver):

- **MAJOR** version: Incompatible API changes
- **MINOR** version: Backwards-compatible functionality
- **PATCH** version: Backwards-compatible bug fixes

Update version in:

1. `Cargo.toml`
2. `pyproject.toml`
3. `CHANGELOG.md`

## Release Checklist

- [ ] Update version numbers
- [ ] Update CHANGELOG.md
- [ ] Run all tests: `make test`
- [ ] Run benchmarks: `make bench`
- [ ] Update documentation
- [ ] Create git tag
- [ ] Build wheels
- [ ] Test on TestPyPI
- [ ] Publish to PyPI
- [ ] Create GitHub release
- [ ] Announce release

## GitHub Release Process

1. **Create Release Notes**

   ```markdown
   ## What's New in v0.1.0
   
   ### Features
   - Feature 1
   - Feature 2
   
   ### Performance
   - Improvement 1
   - Improvement 2
   
   ### Bug Fixes
   - Fix 1
   ```

2. **Create Release on GitHub**
   - Go to Releases → Draft new release
   - Choose tag version
   - Add release notes
   - Attach wheel files
   - Publish release

## Continuous Deployment

### GitHub Actions Setup

Add PyPI token to GitHub Secrets:

1. Generate token on PyPI
2. Add to GitHub: Settings → Secrets → New secret
3. Name: `PYPI_TOKEN`

Create release workflow (`.github/workflows/release.yml`):

```yaml
name: Release

on:
  release:
    types: [published]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    - uses: actions/setup-python@v4
    - uses: actions-rs/toolchain@v1
    - name: Publish
      env:
        MATURIN_PYPI_TOKEN: ${{ secrets.PYPI_TOKEN }}
      run: |
        pip install maturin
        maturin publish
```

## Production Usage

### Installation

```bash
pip install fast-matrix
```

### Docker

```dockerfile
FROM python:3.11-slim

# Install Rust
RUN apt-get update && apt-get install -y curl build-essential
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

# Install fast-matrix
RUN pip install fast-matrix

# Your application code
COPY . /app
WORKDIR /app

CMD ["python", "your_app.py"]
```

### Requirements File

```txt
# requirements.txt
numpy>=1.20.0
fast-matrix>=0.1.0
```

## Performance Monitoring

### Benchmark in Production

```python
import fast_matrix as fm
import time
import logging

def benchmark_operation():
    size = 1000
    a = fm.PyMatrix.random(size, size)
    b = fm.PyMatrix.random(size, size)
    
    start = time.time()
    c = a.matmul_parallel(b)
    duration = time.time() - start
    
    logging.info(f"Matrix multiplication ({size}x{size}): {duration:.3f}s")
    
    return duration

# Monitor performance
duration = benchmark_operation()
if duration > 1.0:
    logging.warning("Matrix operations slower than expected")
```

## Troubleshooting Deployment

### Common Issues

#### 1. Build fails on specific platform

```bash
# Check build locally
docker run --rm -v $(pwd):/io konstin2/maturin build --release
```

#### 2. Import error after installation

```bash
# Check installation
pip show fast-matrix
python -c "import fast_matrix; print(fast_matrix.__file__)"
```

#### 3. Version conflicts

```bash
# Clear cache and reinstall
pip cache purge
pip install --force-reinstall fast-matrix
```

## Support

For deployment issues:

- Check [GitHub Issues](https://github.com/Chaganti-Reddy/fast-matrix/issues)
- Review [CI logs](https://github.com/Chaganti-Reddy/fast-matrix/actions)
- Contact maintainers

## Security

- Keep dependencies updated
- Monitor for security advisories
- Use dependabot for automated updates
- Report security issues privately

## License Compliance

fast-matrix is MIT licensed. Ensure:

- LICENSE file is included in distributions
- Copyright notices are preserved
- Dependencies are compatible

## Analytics (Optional)

Track usage:

- PyPI download statistics
- GitHub star/fork metrics
- User feedback and issues

## Maintenance

Regular tasks:

- Update dependencies quarterly
- Run security audits
- Monitor performance regressions
- Respond to issues and PRs

## Resources

- PyPI: https://pypi.org
- Maturin docs: https://maturin.rs
- GitHub Actions: https://docs.github.com/actions
- Rust releases: https://blog.rust-lang.org
