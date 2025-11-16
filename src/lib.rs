use pyo3::prelude::*;
use pyo3::exceptions::{PyRuntimeError};
use numpy::{PyArray2, PyReadonlyArray2};

mod matrix;
pub use matrix::{Matrix, MatrixError};

impl From<MatrixError> for PyErr {
    fn from(err: MatrixError) -> PyErr {
        PyRuntimeError::new_err(err.to_string())
    }
}

#[pyclass]
#[derive(Clone)]
struct PyMatrix {
    inner: Matrix,
}

#[pymethods]
impl PyMatrix {
    #[new]
    fn new(rows: usize, cols: usize) -> Self {
        Self {
            inner: Matrix::new(rows, cols),
        }
    }

    #[staticmethod]
    fn from_array(arr: PyReadonlyArray2<f64>) -> PyResult<Self> {
        let shape = arr.shape();
        let rows = shape[0];
        let cols = shape[1];
        let data: Vec<f64> = arr.as_slice()?.to_vec();
        
        Ok(Self {
            inner: Matrix::from_vec(rows, cols, data)?,
        })
    }

    #[staticmethod]
    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            inner: Matrix::zeros(rows, cols),
        }
    }

    #[staticmethod]
    fn ones(rows: usize, cols: usize) -> Self {
        Self {
            inner: Matrix::ones(rows, cols),
        }
    }

    #[staticmethod]
    fn eye(n: usize) -> Self {
        Self {
            inner: Matrix::eye(n),
        }
    }

    #[staticmethod]
    fn random(rows: usize, cols: usize) -> Self {
        Self {
            inner: Matrix::random(rows, cols),
        }
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> &'py PyArray2<f64> {
        PyArray2::from_vec2(
            py,
            &(0..self.inner.rows)
                .map(|i| {
                    (0..self.inner.cols)
                        .map(|j| self.inner.get(i, j))
                        .collect()
                })
                .collect::<Vec<Vec<f64>>>(),
        )
        .unwrap()
    }

    fn get(&self, i: usize, j: usize) -> f64 {
        self.inner.get(i, j)
    }

    fn set(&mut self, i: usize, j: usize, value: f64) {
        self.inner.set(i, j, value);
    }

    fn shape(&self) -> (usize, usize) {
        (self.inner.rows, self.inner.cols)
    }

    fn transpose(&self) -> Self {
        Self {
            inner: self.inner.transpose(),
        }
    }

    fn matmul(&self, other: &PyMatrix) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.matmul(&other.inner)?,
        })
    }

    fn matmul_parallel(&self, other: &PyMatrix) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.matmul_parallel(&other.inner)?,
        })
    }

    fn __add__(&self, other: &PyMatrix) -> PyResult<Self> {
        Ok(Self {
            inner: (&self.inner + &other.inner)?,
        })
    }

    fn __sub__(&self, other: &PyMatrix) -> PyResult<Self> {
        Ok(Self {
            inner: (&self.inner - &other.inner)?,
        })
    }

    fn __matmul__(&self, other: &PyMatrix) -> PyResult<Self> {
        self.matmul(other)
    }

    fn lu_decomposition(&self) -> PyResult<(Self, Self)> {
        let (l, u) = self.inner.lu_decomposition()?;
        Ok((Self { inner: l }, Self { inner: u }))
    }

    fn qr_decomposition(&self) -> PyResult<(Self, Self)> {
        let (q, r) = self.inner.qr_decomposition()?;
        Ok((Self { inner: q }, Self { inner: r }))
    }

    fn largest_eigenvalue(&self, max_iterations: Option<usize>) -> PyResult<(f64, Vec<f64>)> {
        let iterations = max_iterations.unwrap_or(1000);
        Ok(self.inner.largest_eigenvalue(iterations)?)
    }

    fn determinant(&self) -> PyResult<f64> {
        Ok(self.inner.determinant()?)
    }

    fn inverse(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.inverse()?,
        })
    }

    fn batch_multiply(&self, matrices: Vec<PyMatrix>) -> PyResult<Vec<Self>> {
        let inner_matrices: Vec<Matrix> = matrices.iter().map(|m| m.inner.clone()).collect();
        let results = self.inner.batch_multiply(&inner_matrices)?;
        Ok(results.into_iter().map(|inner| Self { inner }).collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "PyMatrix({}x{}, data=[...])",
            self.inner.rows, self.inner.cols
        )
    }
}

#[pyfunction]
fn logistic_regression_batch(
    x_matrices: Vec<PyMatrix>,
    y_vectors: Vec<Vec<f64>>,
    weights: &PyMatrix,
    learning_rate: f64,
) -> PyResult<PyMatrix> {
    use rayon::prelude::*;

    let gradients: Vec<Matrix> = x_matrices
        .par_iter()
        .zip(y_vectors.par_iter())
        .map(|(x, y)| {
            let pred = x.inner.matmul_parallel(&weights.inner).unwrap();
            let mut error = Matrix::from_vec(pred.rows, 1, y.clone()).unwrap();
            
            for i in 0..error.rows {
                let sigmoid = 1.0 / (1.0 + (-pred.get(i, 0)).exp());
                error.set(i, 0, sigmoid - error.get(i, 0));
            }
            
            x.inner.transpose().matmul_parallel(&error).unwrap()
        })
        .collect();

    let mut total_gradient = Matrix::zeros(weights.inner.rows, weights.inner.cols);
    for grad in gradients {
        for i in 0..grad.rows {
            for j in 0..grad.cols {
                let val = total_gradient.get(i, j) + grad.get(i, j);
                total_gradient.set(i, j, val);
            }
        }
    }

    let n = x_matrices.len() as f64;
    for i in 0..total_gradient.rows {
        for j in 0..total_gradient.cols {
            let val = total_gradient.get(i, j) / n * learning_rate;
            total_gradient.set(i, j, val);
        }
    }

    Ok(PyMatrix {
        inner: (&weights.inner - &total_gradient)?,
    })
}

#[pymodule]
fn fast_matrix(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<PyMatrix>()?;
    m.add_function(wrap_pyfunction!(logistic_regression_batch, m)?)?;
    Ok(())
}
