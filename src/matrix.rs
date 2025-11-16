use rayon::prelude::*;
use std::ops::{Add, Sub};
use thiserror::Error;
use rand::Rng;

#[derive(Error, Debug)]
pub enum MatrixError {
    #[error("Dimension mismatch: {0}")]
    DimensionMismatch(String),
    #[error("Invalid matrix: {0}")]
    InvalidMatrix(String),
    #[error("Singular matrix")]
    SingularMatrix,
}

pub type Result<T> = std::result::Result<T, MatrixError>;

#[derive(Debug, Clone)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(MatrixError::InvalidMatrix(
                "Data length doesn't match dimensions".to_string(),
            ));
        }
        Ok(Self { rows, cols, data })
    }

    pub fn from_slice(rows: usize, cols: usize, data: &[f64]) -> Result<Self> {
        Self::from_vec(rows, cols, data.to_vec())
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::new(rows, cols)
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![1.0; rows * cols],
        }
    }

    pub fn eye(n: usize) -> Self {
        let mut mat = Self::zeros(n, n);
        for i in 0..n {
            mat.data[i * n + i] = 1.0;
        }
        mat
    }

    pub fn random(rows: usize, cols: usize) -> Self {
        let mut rng = rand::thread_rng();
        let data: Vec<f64> = (0..rows * cols).map(|_| rng.gen()).collect();
        Self { rows, cols, data }
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, value: f64) {
        self.data[i * self.cols + j] = value;
    }

    pub fn transpose(&self) -> Self {
        let mut result = Self::new(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                result.set(j, i, self.get(i, j));
            }
        }
        result
    }

    // Cache-aware blocked matrix multiplication
    pub fn matmul(&self, other: &Matrix) -> Result<Self> {
        if self.cols != other.rows {
            return Err(MatrixError::DimensionMismatch(format!(
                "Cannot multiply {}x{} with {}x{}",
                self.rows, self.cols, other.rows, other.cols
            )));
        }

        const BLOCK_SIZE: usize = 64;
        let mut result = Self::zeros(self.rows, other.cols);

        for i0 in (0..self.rows).step_by(BLOCK_SIZE) {
            for j0 in (0..other.cols).step_by(BLOCK_SIZE) {
                for k0 in (0..self.cols).step_by(BLOCK_SIZE) {
                    let i_end = (i0 + BLOCK_SIZE).min(self.rows);
                    let j_end = (j0 + BLOCK_SIZE).min(other.cols);
                    let k_end = (k0 + BLOCK_SIZE).min(self.cols);

                    for i in i0..i_end {
                        for k in k0..k_end {
                            let a_val = self.get(i, k);
                            for j in j0..j_end {
                                result.data[i * result.cols + j] += a_val * other.get(k, j);
                            }
                        }
                    }
                }
            }
        }

        Ok(result)
    }

    // Parallel matrix multiplication for large matrices
    pub fn matmul_parallel(&self, other: &Matrix) -> Result<Self> {
        if self.cols != other.rows {
            return Err(MatrixError::DimensionMismatch(format!(
                "Cannot multiply {}x{} with {}x{}",
                self.rows, self.cols, other.rows, other.cols
            )));
        }

        let mut result = Self::zeros(self.rows, other.cols);
        const BLOCK_SIZE: usize = 64;

        result
            .data
            .par_chunks_mut(other.cols)
            .enumerate()
            .for_each(|(i, row)| {
                for j in 0..other.cols {
                    let mut sum = 0.0;
                    for k in 0..self.cols {
                        sum += self.get(i, k) * other.get(k, j);
                    }
                    row[j] = sum;
                }
            });

        Ok(result)
    }

    // LU Decomposition
    pub fn lu_decomposition(&self) -> Result<(Matrix, Matrix)> {
        if self.rows != self.cols {
            return Err(MatrixError::InvalidMatrix(
                "LU decomposition requires square matrix".to_string(),
            ));
        }

        let n = self.rows;
        let mut l = Self::eye(n);
        let mut u = self.clone();

        for k in 0..n {
            if u.get(k, k).abs() < 1e-10 {
                return Err(MatrixError::SingularMatrix);
            }

            for i in (k + 1)..n {
                let factor = u.get(i, k) / u.get(k, k);
                l.set(i, k, factor);

                for j in k..n {
                    let val = u.get(i, j) - factor * u.get(k, j);
                    u.set(i, j, val);
                }
            }
        }

        Ok((l, u))
    }

    // QR Decomposition using Gram-Schmidt
    pub fn qr_decomposition(&self) -> Result<(Matrix, Matrix)> {
        let m = self.rows;
        let n = self.cols;

        let mut q = Self::zeros(m, n);
        let mut r = Self::zeros(n, n);

        for j in 0..n {
            let mut v: Vec<f64> = (0..m).map(|i| self.get(i, j)).collect();

            for i in 0..j {
                let mut r_ij = 0.0;
                for k in 0..m {
                    r_ij += self.get(k, j) * q.get(k, i);
                }
                r.set(i, j, r_ij);

                for k in 0..m {
                    v[k] -= r_ij * q.get(k, i);
                }
            }

            let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            r.set(j, j, norm);

            if norm > 1e-10 {
                for i in 0..m {
                    q.set(i, j, v[i] / norm);
                }
            }
        }

        Ok((q, r))
    }

    // Power iteration for eigenvalue computation
    pub fn largest_eigenvalue(&self, max_iterations: usize) -> Result<(f64, Vec<f64>)> {
        if self.rows != self.cols {
            return Err(MatrixError::InvalidMatrix(
                "Eigenvalue computation requires square matrix".to_string(),
            ));
        }

        let n = self.rows;
        let mut v: Vec<f64> = (0..n).map(|_| 1.0).collect();
        let mut eigenvalue = 0.0;

        for _ in 0..max_iterations {
            let mut new_v = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    new_v[i] += self.get(i, j) * v[j];
                }
            }

            let norm: f64 = new_v.iter().map(|x| x * x).sum::<f64>().sqrt();
            eigenvalue = norm;

            for i in 0..n {
                new_v[i] /= norm;
            }

            v = new_v;
        }

        Ok((eigenvalue, v))
    }

    // Batch operations for ML workflows
    pub fn batch_multiply(&self, matrices: &[Matrix]) -> Result<Vec<Matrix>> {
        matrices
            .par_iter()
            .map(|mat| self.matmul(mat))
            .collect()
    }

    pub fn determinant(&self) -> Result<f64> {
        if self.rows != self.cols {
            return Err(MatrixError::InvalidMatrix(
                "Determinant requires square matrix".to_string(),
            ));
        }

        let (_l, u) = self.lu_decomposition()?;
        let mut det = 1.0;
        for i in 0..self.rows {
            det *= u.get(i, i);
        }
        Ok(det)
    }

    pub fn inverse(&self) -> Result<Matrix> {
        if self.rows != self.cols {
            return Err(MatrixError::InvalidMatrix(
                "Inverse requires square matrix".to_string(),
            ));
        }

        let n = self.rows;
        let mut aug = Self::zeros(n, 2 * n);

        // Create augmented matrix [A | I]
        for i in 0..n {
            for j in 0..n {
                aug.set(i, j, self.get(i, j));
            }
            aug.set(i, n + i, 1.0);
        }

        // Gauss-Jordan elimination
        for i in 0..n {
            let pivot = aug.get(i, i);
            if pivot.abs() < 1e-10 {
                return Err(MatrixError::SingularMatrix);
            }

            for j in 0..(2 * n) {
                aug.set(i, j, aug.get(i, j) / pivot);
            }

            for k in 0..n {
                if k != i {
                    let factor = aug.get(k, i);
                    for j in 0..(2 * n) {
                        let val = aug.get(k, j) - factor * aug.get(i, j);
                        aug.set(k, j, val);
                    }
                }
            }
        }

        let mut result = Self::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                result.set(i, j, aug.get(i, n + j));
            }
        }

        Ok(result)
    }
}

impl Add for &Matrix {
    type Output = Result<Matrix>;

    fn add(self, other: Self) -> Self::Output {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(MatrixError::DimensionMismatch(
                "Matrices must have same dimensions for addition".to_string(),
            ));
        }

        let data: Vec<f64> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a + b)
            .collect();

        Ok(Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }
}

impl Sub for &Matrix {
    type Output = Result<Matrix>;

    fn sub(self, other: Self) -> Self::Output {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(MatrixError::DimensionMismatch(
                "Matrices must have same dimensions for subtraction".to_string(),
            ));
        }

        let data: Vec<f64> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a - b)
            .collect();

        Ok(Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matrix_creation() {
        let mat = Matrix::zeros(3, 3);
        assert_eq!(mat.rows, 3);
        assert_eq!(mat.cols, 3);
        assert_eq!(mat.data.len(), 9);
    }

    #[test]
    fn test_identity() {
        let eye = Matrix::eye(3);
        assert_eq!(eye.get(0, 0), 1.0);
        assert_eq!(eye.get(1, 1), 1.0);
        assert_eq!(eye.get(0, 1), 0.0);
    }

    #[test]
    fn test_multiplication() {
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Matrix::from_vec(2, 2, vec![2.0, 0.0, 1.0, 2.0]).unwrap();
        let c = a.matmul(&b).unwrap();
        
        assert_eq!(c.get(0, 0), 4.0);
        assert_eq!(c.get(0, 1), 4.0);
        assert_eq!(c.get(1, 0), 10.0);
        assert_eq!(c.get(1, 1), 8.0);
    }

    #[test]
    fn test_transpose() {
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let at = a.transpose();
        
        assert_eq!(at.rows, 3);
        assert_eq!(at.cols, 2);
        assert_eq!(at.get(0, 0), 1.0);
        assert_eq!(at.get(1, 0), 2.0);
    }

    #[test]
    fn test_lu_decomposition() {
        let a = Matrix::from_vec(3, 3, vec![
            4.0, 3.0, 2.0,
            3.0, 4.0, 3.0,
            2.0, 3.0, 4.0
        ]).unwrap();
        
        let (l, u) = a.lu_decomposition().unwrap();
        let reconstructed = l.matmul(&u).unwrap();
        
        for i in 0..3 {
            for j in 0..3 {
                assert!((reconstructed.get(i, j) - a.get(i, j)).abs() < 1e-10);
            }
        }
    }
}
