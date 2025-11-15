.PHONY: help install build test bench clean format lint run-example docs

help:
	@echo "fast-matrix Development Commands"
	@echo "================================="
	@echo ""
	@echo "  make install      - Set up development environment"
	@echo "  make build        - Build the library (release mode)"
	@echo "  make test         - Run all tests"
	@echo "  make bench        - Run benchmarks"
	@echo "  make format       - Format code"
	@echo "  make lint         - Run linters"
	@echo "  make clean        - Clean build artifacts"
	@echo "  make run-example  - Run example demo"
	@echo "  make docs         - Generate documentation"
	@echo ""

install:
	@echo "Setting up development environment..."
	python3 -m venv venv
	. venv/bin/activate && pip install --upgrade pip
	. venv/bin/activate && pip install maturin numpy pytest
	@echo "Done! Activate with: source venv/bin/activate"

build:
	@echo "Building fast-matrix in release mode..."
	maturin develop --release

build-dev:
	@echo "Building fast-matrix in debug mode..."
	maturin develop

test:
	@echo "Running Rust tests..."
	cargo test --release
	@echo ""
	@echo "Running Python tests..."
	pytest tests/ -v

bench:
	@echo "Running Rust benchmarks..."
	cargo bench
	@echo ""
	@echo "Running Python benchmarks..."
	python benchmark.py

format:
	@echo "Formatting Rust code..."
	cargo fmt
	@echo "Formatting done!"

lint:
	@echo "Running clippy..."
	cargo clippy -- -D warnings
	@echo "Checking format..."
	cargo fmt -- --check

clean:
	@echo "Cleaning build artifacts..."
	cargo clean
	rm -rf target/
	rm -rf dist/
	rm -rf *.egg-info/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.so" -delete
	@echo "Clean complete!"

run-example:
	@echo "Running demo example..."
	python examples/demo.py

docs:
	@echo "Generating documentation..."
	cargo doc --no-deps --open

wheel:
	@echo "Building wheel..."
	maturin build --release
	@echo "Wheel built in target/wheels/"

publish-test:
	@echo "Publishing to TestPyPI..."
	maturin publish --repository testpypi

publish:
	@echo "Publishing to PyPI..."
	@read -p "Are you sure you want to publish to PyPI? (y/N) " confirm && \
	if [ "$$confirm" = "y" ]; then \
		maturin publish; \
	else \
		echo "Cancelled."; \
	fi

check: format lint test
	@echo "All checks passed!"
