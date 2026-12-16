#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include <cufft.h>

// Column-major storage: one contiguous n-vector per orbital.
namespace cm_split {
constexpr int block = 256;
constexpr int depth = 3;
constexpr int gram_dim = 2 * depth + 1;
inline int grid(int size) { return 1 + (size - 1) / block; }

inline void copy_device(double* dst, const double* src, int size) {
    ck(cudaMemcpyAsync(dst, src, sizeof(double) * size, cudaMemcpyDeviceToDevice, 0));
}
__device__ inline double soft(double x, double threshold) {
    return copysign(fmax(fabs(x) - threshold, 0.0), x);
}
__global__ void shrink(const double* z, double* x, double threshold, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) x[i] = soft(z[i], threshold);
}
__global__ void reflect(const double* z, const double* x, double* hx,
                        double gamma, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) hx[i] = 2 * x[i] - z[i] - (2 * gamma) * hx[i];
}
__global__ void ordinary_update(double* z, const double* x, const double* y, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) z[i] += y[i] - x[i];
}

// B contains (delta G, delta z) pairs followed by the current residual G=z-Tz.
// The pairs form a ring. Once full, their order is immaterial to least squares.
__global__ void record(const double* z, const double* x, const double* y,
                       double* previous_z, double* previous_g, double* B,
                       int slot, bool have_previous, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const double g = x[i] - y[i];
    if (have_previous) {
        B[size_t(2 * slot) * size + i] = g - previous_g[i];
        B[size_t(2 * slot + 1) * size + i] = z[i] - previous_z[i];
    }
    B[size_t(gram_dim - 1) * size + i] = g;
    previous_z[i] = z[i];
    previous_g[i] = g;
}
struct Coefficients { double value[depth]{}; };

// Solve (Y'Y + ridge*(||Y||² + ||S||²) I) q = Y'G.
inline bool fit(const double* gram, int m, Coefficients& q) {
    auto dot = [gram](int i, int j) { return gram[i + j * gram_dim]; };
    double scale = 0.0;
    for (int j = 0; j < m; ++j)
        scale += dot(2*j, 2*j) + dot(2*j+1, 2*j+1);
    if (!(scale > 0.0) || !std::isfinite(scale)) return false;
    double chol[depth][depth]{};
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j <= i; ++j) {
            double v = dot(2*i, 2*j);
            if (i == j) v += 1e-6 * scale;
            for (int k = 0; k < j; ++k) v -= chol[i][k] * chol[j][k];
            if (i == j && !(v > 0.0)) return false;
            chol[i][j] = (i == j) ? std::sqrt(v) : v / chol[j][j];
        }
        double rhs = dot(2*i, gram_dim - 1);
        for (int j = 0; j < i; ++j) rhs -= chol[i][j] * q.value[j];
        q.value[i] = rhs / chol[i][i];
    }
    for (int i = m-1; i >= 0; --i) {
        for (int j = i+1; j < m; ++j) q.value[i] -= chol[j][i] * q.value[j];
        q.value[i] /= chol[i][i];
        if (!std::isfinite(q.value[i])) return false;
    }
    return true;
}
__global__ void mix(double* z, const double* B, Coefficients q, int m, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    double candidate = z[i] - B[size_t(gram_dim - 1) * size + i];
    for (int j = 0; j < m; ++j)
        candidate -= q.value[j] * (B[size_t(2*j+1)*size+i] - B[size_t(2*j)*size+i]);
    z[i] = candidate;
}

inline void check_fft(cufftResult status, const char* operation) {
    if (status != CUFFT_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuFFT status " + std::to_string(status));
}
struct Plan {
    cufftHandle handle{};
    Plan(int n, int batches, cufftType type) {
        check_fft(cufftPlan1d(&handle, n, type, batches), "cufftPlan1d");
    }
    ~Plan() { cufftDestroy(handle); }
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
};
__global__ void soc_rhs(const double* p, const double* q, const double* z, const double* b,
                        double penalty, double* rhs, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) rhs[i] = penalty * ((p[i]-z[i]) + (q[i]-b[i]));
}
__global__ void spectral_scale(cufftDoubleComplex* spectrum, const double* inverse,
                               int frequencies, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const double weight = inverse[i % frequencies];
    spectrum[i].x *= weight;
    spectrum[i].y *= weight;
}
__global__ void soc_shadows(const double* x, const double* z, double* b, double* q,
                            double* polar_input, double threshold, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const double a = x[i] + b[i];
    q[i] = soft(a, threshold);
    b[i] = a - q[i];
    polar_input[i] = x[i] + z[i];
}
__global__ void soc_dual(const double* polar_input, const double* p, double* z, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) z[i] = polar_input[i] - p[i];
}
} // namespace cm_split

struct DYS {
    CM& c;
    const bool aa;
    double gamma;
    int iterations = 0, accepted = 0, rejected = 0;
    double first_gap = 0;
    Buf z, x, work, y, prev_z, prev_g, basis, gram_gpu;

    DYS(CM& context, const double* initial, bool accelerated)
        : c(context), aa(accelerated), gamma(1.0/context.L),
          z(c.N), x(c.N), work(c.N), y(c.N),
          prev_z(aa ? c.N : 1), prev_g(aa ? c.N : 1),
          basis(aa ? size_t(cm_split::gram_dim)*c.N : 1),
          gram_gpu(aa ? cm_split::gram_dim*cm_split::gram_dim : 1) {
        if (!(gamma > 0.0) || !std::isfinite(gamma))
            throw std::invalid_argument("DYS requires finite, positive L");
        cm_split::copy_device(z.d, initial, c.N);
        cm_split::copy_device(y.d, initial, c.N);
        if (aa) ck(cudaMemsetAsync(basis.d, 0, sizeof(double)*cm_split::gram_dim*c.N, 0));
    }
    const double* point() const { return y.d; }

    bool step() {
        using namespace cm_split;
        const int nblocks = grid(c.N);
        shrink<<<nblocks,block>>>(z.d, x.d, gamma*c.mu, c.N);
        c.hx(x.d, work.d);
        reflect<<<nblocks,block>>>(z.d, x.d, work.d, gamma, c.N);
        c.polar(work.d, y.d);
        if (!aa) {
            ordinary_update<<<nblocks,block>>>(z.d, x.d, y.d, c.N);
        } else {
            const int slot = iterations ? (iterations - 1) % depth : 0;
            record<<<nblocks,block>>>(z.d, x.d, y.d, prev_z.d, prev_g.d,
                                     basis.d, slot, iterations > 0, c.N);
            if (iterations == 0) {
                first_gap = std::sqrt(c.dot(prev_g.d, prev_g.d));
                if (!std::isfinite(first_gap)) return false;
                ordinary_update<<<nblocks,block>>>(z.d, x.d, y.d, c.N);
            } else {
                const double one = 1.0, zero = 0.0;
                if (cublasDgemm(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, gram_dim, gram_dim,
                                c.N, &one, basis.d, c.N, basis.d, c.N,
                                &zero, gram_gpu.d, gram_dim) != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("Anderson history Gram product failed");
                double gram[gram_dim*gram_dim];
                ck(cudaMemcpy(gram, gram_gpu.d, sizeof(gram), cudaMemcpyDeviceToHost));
                const int m = iterations < depth ? iterations : depth;
                const double gap = std::sqrt(gram[gram_dim*gram_dim-1]);
                if (!std::isfinite(gap)) return false;
                Coefficients q{};
                const bool accept = gap <= first_gap * std::pow(accepted + 1.0, -1.1)
                                    && fit(gram, m, q);
                if (accept) {
                    mix<<<nblocks,block>>>(z.d, basis.d, q, m, c.N);
                    ++accepted;
                } else {
                    ordinary_update<<<nblocks,block>>>(z.d, x.d, y.d, c.N);
                    ++rejected;
                }
            }
        }
        ck(cudaGetLastError());
        ++iterations;
        return true;
    }
};

// SOC splitting from Chen et al.'s soc_CM.m. P is the feasible output; both
// multipliers start at zero. The shared accuracy checker replaces its stopping rule.
struct SOC {
    CM& c;
    const int frequencies;
    const double penalty;
    int iterations = 0;
    Buf p, q, z, b, x, tmp, spectrum, inverse;
    cm_split::Plan fwd, inv;
    SOC(CM& context, const double* initial)
        : c(context), frequencies(c.n/2 + 1), penalty(1.0 + c.N*c.mu/25.0),
          p(c.N), q(c.N), z(c.N), b(c.N), x(c.N), tmp(c.N),
          spectrum(size_t(2)*frequencies*c.p), inverse(frequencies),
          fwd(c.n, c.p, CUFFT_D2Z), inv(c.n, c.p, CUFFT_Z2D) {
        cm_split::copy_device(p.d, initial, c.N);
        cm_split::copy_device(q.d, initial, c.N);
        ck(cudaMemsetAsync(z.d, 0, sizeof(double)*c.N, 0));
        ck(cudaMemsetAsync(b.d, 0, sizeof(double)*c.N, 0));
        std::vector<double> inv_symbol(frequencies);
        const double dx = 50.0/c.n;
        const double pi = std::acos(-1.0);
        for (int k = 0; k < frequencies; ++k) {
            const double sine = std::sin(pi*k/c.n);
            const double eig_h = 2*sine*sine/(dx*dx);
            // cuFFT's inverse is unnormalized.
            inv_symbol[k] = 1.0/(c.n*(2*eig_h + 2*penalty));
        }
        ck(cudaMemcpy(inverse.d, inv_symbol.data(), sizeof(double)*frequencies, cudaMemcpyHostToDevice));
    }
    const double* point() const { return p.d; }
    bool step() {
        using namespace cm_split;
        const int blocks = grid(c.N);
        soc_rhs<<<blocks,block>>>(p.d,q.d,z.d,b.d,penalty,tmp.d,c.N);
        auto* freq = reinterpret_cast<cufftDoubleComplex*>(spectrum.d);
        check_fft(cufftExecD2Z(fwd.handle,tmp.d,freq), "SOC forward FFT");
        spectral_scale<<<grid(frequencies*c.p),block>>>(freq,inverse.d,frequencies,frequencies*c.p);
        check_fft(cufftExecZ2D(inv.handle,freq,x.d), "SOC inverse FFT");
        soc_shadows<<<blocks,block>>>(x.d,z.d,b.d,q.d,tmp.d,c.mu/penalty,c.N);
        c.polar(tmp.d,p.d);
        soc_dual<<<blocks,block>>>(tmp.d,p.d,z.d,c.N);
        ck(cudaGetLastError());
        ++iterations;
        return true;
    }
};
