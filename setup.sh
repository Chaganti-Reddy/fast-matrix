#!/bin/bash

set -e

echo "=========================================="
echo "fast-matrix Setup Script"
echo "=========================================="
echo ""

if ! command -v cargo &> /dev/null; then
    echo "Rust is not installed!"
    echo "Please install Rust from: https://rustup.rs/"
    exit 1
fi

echo "Rust is installed: $(rustc --version)"

if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo "Python3 is not installed!"
    exit 1
fi

if command -v python3 &> /dev/null; then
    PYTHON=python3
else
    PYTHON=python
fi

echo "Python is installed: $($PYTHON --version)"

if [ ! -d "venv" ]; then
    echo ""
    echo "Creating Python virtual environment..."
    $PYTHON -m venv venv
    echo "Virtual environment created"
fi

echo ""
echo "Activating virtual environment..."
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
else
    source venv/Scripts/activate
fi

echo ""
echo "Installing Python dependencies..."

$PYTHON -m pip install --upgrade pip || echo " Pip upgrade had issues, continuing..."
$PYTHON -m pip install maturin numpy pytest

echo ""
echo "Building fast-matrix library..."
maturin develop --release

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "To use the library:"
echo "  1. Activate the virtual environment:"
echo "     Linux/macOS: source venv/bin/activate"
echo "     Windows:     source venv/Scripts/activate"
echo "  2. Run examples: python examples/demo.py"
echo "  3. Run tests: cargo test"
echo "  4. Run benchmarks: cargo bench"
echo ""
echo "To deactivate the virtual environment: deactivate"
echo ""