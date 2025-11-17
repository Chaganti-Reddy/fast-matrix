use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use fast_matrix::Matrix;

fn benchmark_matrix_multiplication(c: &mut Criterion) {
    let mut group = c.benchmark_group("matrix_multiplication");
    
    for size in [100, 500, 1000, 2000].iter() {
        let a = Matrix::random(*size, *size);
        let b = Matrix::random(*size, *size);
        
        group.bench_with_input(
            BenchmarkId::new("sequential", size),
            size,
            |bencher, _| {
                bencher.iter(|| {
                    black_box(a.matmul(&b).unwrap())
                });
            },
        );
        
        group.bench_with_input(
            BenchmarkId::new("parallel", size),
            size,
            |bencher, _| {
                bencher.iter(|| {
                    black_box(a.matmul_parallel(&b).unwrap())
                });
            },
        );
    }
    
    group.finish();
}

fn benchmark_lu_decomposition(c: &mut Criterion) {
    let mut group = c.benchmark_group("lu_decomposition");
    
    for size in [50, 100, 200, 500].iter() {
        let a = Matrix::random(*size, *size);
        
        group.bench_with_input(
            BenchmarkId::from_parameter(size),
            size,
            |bencher, _| {
                bencher.iter(|| {
                    black_box(a.lu_decomposition().unwrap())
                });
            },
        );
    }
    
    group.finish();
}

fn benchmark_qr_decomposition(c: &mut Criterion) {
    let mut group = c.benchmark_group("qr_decomposition");
    
    for size in [50, 100, 200, 500].iter() {
        let a = Matrix::random(*size, *size);
        
        group.bench_with_input(
            BenchmarkId::from_parameter(size),
            size,
            |bencher, _| {
                bencher.iter(|| {
                    black_box(a.qr_decomposition().unwrap())
                });
            },
        );
    }
    
    group.finish();
}

fn benchmark_eigenvalue(c: &mut Criterion) {
    let mut group = c.benchmark_group("eigenvalue_computation");
    
    for size in [50, 100, 200].iter() {
        let a = Matrix::random(*size, *size);
        
        group.bench_with_input(
            BenchmarkId::from_parameter(size),
            size,
            |bencher, _| {
                bencher.iter(|| {
                    black_box(a.largest_eigenvalue(100).unwrap())
                });
            },
        );
    }
    
    group.finish();
}

fn benchmark_transpose(c: &mut Criterion) {
    let mut group = c.benchmark_group("transpose");
    
    for size in [100, 500, 1000, 2000].iter() {
        let a = Matrix::random(*size, *size);
        
        group.bench_with_input(
            BenchmarkId::from_parameter(size),
            size,
            |bencher, _| {
                bencher.iter(|| {
                    black_box(a.transpose())
                });
            },
        );
    }
    
    group.finish();
}

criterion_group!(
    benches,
    benchmark_matrix_multiplication,
    benchmark_lu_decomposition,
    benchmark_qr_decomposition,
    benchmark_eigenvalue,
    benchmark_transpose
);
criterion_main!(benches);
