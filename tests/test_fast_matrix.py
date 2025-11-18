import pytest
import numpy as np
import fast_matrix as fm

class TestMatrixCreation:
    def test_zeros(self):
        mat = fm.PyMatrix.zeros(3, 3)
        assert mat.shape() == (3, 3)
        np_mat = mat.to_numpy()
        assert np.allclose(np_mat, np.zeros((3, 3)))
    
    def test_ones(self):
        mat = fm.PyMatrix.ones(2, 4)
        assert mat.shape() == (2, 4)
        np_mat = mat.to_numpy()
        assert np.allclose(np_mat, np.ones((2, 4)))
    
    def test_eye(self):
        mat = fm.PyMatrix.eye(4)
        np_mat = mat.to_numpy()
        assert np.allclose(np_mat, np.eye(4))
    
    def test_from_array(self):
        np_arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
        mat = fm.PyMatrix.from_array(np_arr)
        assert mat.shape() == (2, 3)
        assert np.allclose(mat.to_numpy(), np_arr)

class TestMatrixOperations:
    def test_transpose(self):
        np_arr = np.random.rand(3, 4)
        mat = fm.PyMatrix.from_array(np_arr)
        mat_t = mat.transpose()
        
        assert mat_t.shape() == (4, 3)
        assert np.allclose(mat_t.to_numpy(), np_arr.T)
    
    def test_addition(self):
        a = np.random.rand(3, 3)
        b = np.random.rand(3, 3)
        
        fm_a = fm.PyMatrix.from_array(a)
        fm_b = fm.PyMatrix.from_array(b)
        fm_c = fm_a + fm_b
        
        assert np.allclose(fm_c.to_numpy(), a + b)
    
    def test_subtraction(self):
        a = np.random.rand(3, 3)
        b = np.random.rand(3, 3)
        
        fm_a = fm.PyMatrix.from_array(a)
        fm_b = fm.PyMatrix.from_array(b)
        fm_c = fm_a - fm_b
        
        assert np.allclose(fm_c.to_numpy(), a - b)
    
    def test_matmul(self):
        a = np.random.rand(3, 4)
        b = np.random.rand(4, 5)
        
        fm_a = fm.PyMatrix.from_array(a)
        fm_b = fm.PyMatrix.from_array(b)
        fm_c = fm_a.matmul(fm_b)
        
        assert fm_c.shape() == (3, 5)
        assert np.allclose(fm_c.to_numpy(), a @ b, rtol=1e-5)
    
    def test_matmul_parallel(self):
        a = np.random.rand(100, 100)
        b = np.random.rand(100, 100)
        
        fm_a = fm.PyMatrix.from_array(a)
        fm_b = fm.PyMatrix.from_array(b)
        fm_c = fm_a.matmul_parallel(fm_b)
        
        assert np.allclose(fm_c.to_numpy(), a @ b, rtol=1e-5)
    
    def test_matmul_operator(self):
        a = np.random.rand(3, 4)
        b = np.random.rand(4, 5)
        
        fm_a = fm.PyMatrix.from_array(a)
        fm_b = fm.PyMatrix.from_array(b)
        fm_c = fm_a @ fm_b
        
        assert np.allclose(fm_c.to_numpy(), a @ b, rtol=1e-5)

class TestDecompositions:
    def test_lu_decomposition(self):
        # Create a well-conditioned matrix
        a = np.array([
            [4.0, 3.0, 2.0],
            [3.0, 4.0, 3.0],
            [2.0, 3.0, 4.0]
        ])
        
        fm_a = fm.PyMatrix.from_array(a)
        l, u = fm_a.lu_decomposition()
        
        # Verify L is lower triangular
        l_np = l.to_numpy()
        assert np.allclose(l_np, np.tril(l_np))
        
        # Verify U is upper triangular
        u_np = u.to_numpy()
        assert np.allclose(u_np, np.triu(u_np))
        
        # Verify A = L @ U
        reconstructed = l_np @ u_np
        assert np.allclose(reconstructed, a, rtol=1e-10)
    
    def test_qr_decomposition(self):
        a = np.random.rand(5, 4)
        fm_a = fm.PyMatrix.from_array(a)
        q, r = fm_a.qr_decomposition()
        
        q_np = q.to_numpy()
        r_np = r.to_numpy()
        
        # Verify R is upper triangular
        assert np.allclose(r_np, np.triu(r_np), rtol=1e-10)
        
        # Verify A ≈ Q @ R
        reconstructed = q_np @ r_np
        assert np.allclose(reconstructed, a, rtol=1e-5)
        
        # Verify Q has orthonormal columns
        qtq = q_np.T @ q_np
        assert np.allclose(qtq, np.eye(4), rtol=1e-5)

class TestMatrixProperties:
    def test_determinant(self):
        a = np.array([
            [4.0, 3.0],
            [3.0, 2.0]
        ])
        
        fm_a = fm.PyMatrix.from_array(a)
        det = fm_a.determinant()
        np_det = np.linalg.det(a)
        
        assert np.isclose(det, np_det)
    
    def test_inverse(self):
        a = np.array([
            [4.0, 3.0],
            [3.0, 2.0]
        ])
        
        fm_a = fm.PyMatrix.from_array(a)
        fm_inv = fm_a.inverse()
        
        # Verify A @ A^-1 ≈ I
        identity = fm_a @ fm_inv
        assert np.allclose(identity.to_numpy(), np.eye(2), rtol=1e-10)
    
    def test_eigenvalue(self):
        # Symmetric matrix has real eigenvalues
        a = np.array([
            [4.0, 1.0, 2.0],
            [1.0, 3.0, 1.0],
            [2.0, 1.0, 5.0]
        ])
        
        fm_a = fm.PyMatrix.from_array(a)
        eigenvalue, eigenvector = fm_a.largest_eigenvalue(1000)
        
        # Verify eigenvalue is positive
        assert eigenvalue > 0
        
        # Compare with NumPy
        np_eigenvalues = np.linalg.eigvals(a)
        max_np_eigenvalue = np.max(np.abs(np_eigenvalues))
        
        # Should be close to largest eigenvalue
        assert np.isclose(eigenvalue, max_np_eigenvalue, rtol=1e-2)

class TestBatchOperations:
    def test_batch_multiply(self):
        weights = fm.PyMatrix.from_array(np.random.rand(10, 5))
        matrices = [fm.PyMatrix.from_array(np.random.rand(5, 3)) for _ in range(4)]
        
        results = weights.batch_multiply(matrices)
        
        assert len(results) == 4
        for result in results:
            assert result.shape() == (10, 3)

class TestEdgeCases:
    def test_dimension_mismatch(self):
        a = fm.PyMatrix.from_array(np.random.rand(3, 4))
        b = fm.PyMatrix.from_array(np.random.rand(5, 6))
        
        with pytest.raises(Exception):
            c = a.matmul(b)
    
    def test_large_matrix(self):
        # Test that large matrices work
        a = fm.PyMatrix.random(1000, 1000)
        b = fm.PyMatrix.random(1000, 1000)
        c = a.matmul_parallel(b)
        
        assert c.shape() == (1000, 1000)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
