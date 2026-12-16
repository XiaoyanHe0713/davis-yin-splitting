#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

inline void ck(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

inline void cm_check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS error " + std::to_string(int(status)));
}

inline void cm_check_solver(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("cuSOLVER error " + std::to_string(int(status)));
}

struct Buf {
    double* d = nullptr;

    explicit Buf(size_t elements = 0) {
        if (elements) {
            if (elements > std::numeric_limits<size_t>::max() / sizeof(double))
                throw std::overflow_error("device buffer size overflow");
            ck(cudaMalloc(reinterpret_cast<void**>(&d), elements * sizeof(double)));
        }
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& other) noexcept : d(std::exchange(other.d, nullptr)) {}
    Buf& operator=(Buf&& other) noexcept {
        std::swap(d, other.d);
        return *this;
    }
    ~Buf() { if (d) cudaFree(d); }
};

namespace cm_core {
inline int element_count(int n, int p) {
    if (n < 2 || p < 1 || p > n || n > std::numeric_limits<int>::max() / p)
        throw std::invalid_argument("require 2 <= n, 1 <= p <= n and n*p <= INT_MAX");
    return n * p;
}

__global__ void hamiltonian(int n, int count, double scale, const double* x, double* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int row = i % n;
    const int prev = row == 0 ? i + n - 1 : i - 1;
    const int next = row == n - 1 ? i - n + 1 : i + 1;
    y[i] = scale * ((x[i] - x[prev]) + (x[i] - x[next]));
}

__global__ void energy_density(int n, int count, double scale, double mu,
                               const double* x, double* density) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int next = (i % n == n - 1) ? i - n + 1 : i + 1;
    const double jump = x[next] - x[i];
    density[i] = scale * jump * jump + mu * fabs(x[i]);
}

__global__ void subtract_identity(double* gram, int p) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < p) gram[j * p + j] -= 1.0;
}
} // namespace cm_core

// All matrices are device-resident, FP64 and column-major. H is the
// periodic free-electron finite-difference Hamiltonian on [0, 50).
struct CM {
    int n, p, N;
    double L, mu;
    cublasHandle_t blas = nullptr;
#ifdef CM_COUNT_WORK
    // Passive host-side counters for applications of H and polar projections.
    long long hx_calls = 0, polar_calls = 0;
#endif

private:
    double stencil_scale;
    Buf scratch, svd_input, svd_left, svd_right_t, singular, gram, svd_work;
    int svd_lwork = 0;
    int* svd_info = nullptr;
    cusolverDnHandle_t solver = nullptr;

    void release_handles() noexcept {
        if (svd_info) cudaFree(svd_info);
        if (solver) cusolverDnDestroy(solver);
        if (blas) cublasDestroy(blas);
    }

public:
    CM(int rows, int columns, double weight)
        : n(rows), p(columns), N(cm_core::element_count(rows, columns)), L(0), mu(weight),
          stencil_scale(0.5 * (n / 50.0) * (n / 50.0)),
          scratch(N), svd_input(N), svd_left(N), svd_right_t(size_t(p) * p),
          singular(p), gram(size_t(p) * p) {
        if (!std::isfinite(mu) || mu < 0) throw std::invalid_argument("require finite mu >= 0");
        const double largest_sine = std::sin(std::acos(-1.0) * (n / 2) / n);
        L = 8 * stencil_scale * largest_sine * largest_sine;
        try {
            cm_check_blas(cublasCreate(&blas));
            cm_check_blas(cublasSetStream(blas, nullptr));
            cm_check_blas(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST));
            cm_check_solver(cusolverDnCreate(&solver));
            cm_check_solver(cusolverDnSetStream(solver, nullptr));
            cm_check_solver(cusolverDnDgesvd_bufferSize(solver, n, p, &svd_lwork));
            svd_work = Buf(svd_lwork);
            ck(cudaMalloc(reinterpret_cast<void**>(&svd_info), sizeof(int)));
        } catch (...) {
            release_handles();
            throw;
        }
    }
    CM(const CM&) = delete;
    CM& operator=(const CM&) = delete;
    ~CM() { release_handles(); }

    void hx(const double* x, double* out) {
#ifdef CM_COUNT_WORK
        ++hx_calls;
#endif
        double* dst = (x == out) ? scratch.d : out;
        cm_core::hamiltonian<<<1 + (N - 1) / 256, 256>>>(n, N, stencil_scale, x, dst);
        ck(cudaGetLastError());
        if (dst != out) ck(cudaMemcpyAsync(out, dst, size_t(N) * sizeof(double), cudaMemcpyDeviceToDevice));
    }

    double dot(const double* a, const double* b) {
        double result;
        cm_check_blas(cublasDdot(blas, N, a, 1, b, 1, &result));
        return result;
    }

    double obj(const double* x) {
        cm_core::energy_density<<<1 + (N - 1) / 256, 256>>>(n, N, stencil_scale, mu, x, scratch.d);
        ck(cudaGetLastError());
        double result;
        cm_check_blas(cublasDasum(blas, N, scratch.d, 1, &result));
        return result;
    }

    double feasibility(const double* x) {
        const double one = 1.0, zero = 0.0;
        cm_check_blas(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, p, p, n,
                                  &one, x, n, x, n, &zero, gram.d, p));
        cm_core::subtract_identity<<<1 + (p - 1) / 128, 128>>>(gram.d, p);
        ck(cudaGetLastError());
        double norm;
        cm_check_blas(cublasDnrm2(blas, p * p, gram.d, 1, &norm));
        return norm / std::sqrt(double(p));
    }

    void polar(const double* input, double* out) {
#ifdef CM_COUNT_WORK
        ++polar_calls;
#endif
        // Direct economy SVD avoids squaring the condition number. At rank
        // loss, the completed singular vector bases still give a nearest frame.
        ck(cudaMemcpyAsync(svd_input.d, input, size_t(N) * sizeof(double), cudaMemcpyDeviceToDevice));
        cm_check_solver(cusolverDnDgesvd(solver, 'S', 'A', n, p, svd_input.d, n, singular.d,
                                         svd_left.d, n, svd_right_t.d, p,
                                         svd_work.d, svd_lwork, nullptr, svd_info));
        int info;
        ck(cudaMemcpy(&info, svd_info, sizeof(info), cudaMemcpyDeviceToHost));
        if (info != 0) throw std::runtime_error("polar SVD returned info " + std::to_string(info));
        const double one = 1.0, zero = 0.0;
        cm_check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, p, p,
                                  &one, svd_left.d, n, svd_right_t.d, p, &zero, out, n));
    }
};
