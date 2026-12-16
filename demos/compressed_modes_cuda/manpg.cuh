#pragma once
// Include after core.cuh. The outer loop follows Chen, Ma, So and Zhang,
// ManPG for compressed modes, and the adaptive rule in manpg_CMS_adap.m.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cm_manpg {

// B is a symmetric, scaled dual multiplier. D(B) minimizes the tangent
// subproblem Lagrangian with the tangent equality relaxed:
// D = soft(X - 2t H X + XB, mu*t) - X.
__global__ void tangent_direction(const double* x, const double* hx,
                                  const double* b, double* d, double* active,
                                  int n, int p, double t, double threshold) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n * p) return;
    int row = k % n, col = k / n;
    double xb = 0.0;
    for (int j = 0; j < p; ++j) xb += x[row + n*j] * b[j + p*col];
    double shift = xb - 2.0*t*hx[k];
    double input = x[k] + shift;
    // Evaluate soft(input) - x without subtracting nearly equal numbers.
    if (input > threshold) {
        d[k] = shift - threshold;
        active[k] = 1.0;
    } else if (input < -threshold) {
        d[k] = shift + threshold;
        active[k] = 1.0;
    } else {
        d[k] = -x[k];
        active[k] = 0.0;
    }
}

// First p^2 outputs are X^T D. The optional p^3 following outputs are
// masked row Gram matrices G_b = X^T diag(active[:,b]) X, which yield
// the generalized derivative of sym(X^T D) in symmetric coordinates.
__global__ void tangent_moments(const double* x, const double* d,
                                const double* active, double* result,
                                int n, int p) {
    constexpr int threads = 128;
    __shared__ double partial[threads];
    const int feature = blockIdx.x;
    const bool gram = feature >= p*p;
    const int offset = gram ? feature - p*p : feature;
    const int i = offset % p, j = (offset / p) % p, mask_col = offset / (p*p);
    double sum = 0.0;
    for (int row = threadIdx.x; row < n; row += threads) {
        double left = x[row + n*i];
        if (gram) sum += left * x[row + n*j] * active[row + n*mask_col];
        else sum += left * d[row + n*j];
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = threads/2; stride; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (!threadIdx.x) result[feature] = partial[0];
}

__global__ void tangent_trial(const double* x, const double* direction,
                              double* destination, double alpha, int count) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k < count) destination[k] = x[k] + alpha*direction[k];
}

// A normal multiplier suggested by a valid l1 subgradient at the current X.
__global__ void initial_subgradient(const double* x, const double* hx,
                                    double* scaled, int count, double t, double mu) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) {
        const double sign = (x[k] > 0.0) - (x[k] < 0.0);
        scaled[k] = t * (2.0*hx[k] + mu*sign);
    }
}

struct SymEntry {
    int i, j;
    double weight;
};

inline double small_dot(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) sum += a[i]*b[i];
    return sum;
}

// Dense SPD solve for the regularized generalized Jacobian (order 10 at p=4).
inline bool cholesky_solve(std::vector<double>& a, std::vector<double>& b) {
    size_t m = b.size();
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double v = a[i*m+j];
            for (size_t k = 0; k < j; ++k) v -= a[i*m+k]*a[j*m+k];
            if (i == j) {
                if (!(v > 0.0) || !std::isfinite(v)) return false;
                a[i*m+j] = std::sqrt(v);
            } else {
                a[i*m+j] = v/a[j*m+j];
            }
        }
    }
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < i; ++j) b[i] -= a[i*m+j]*b[j];
        b[i] /= a[i*m+i];
    }
    for (size_t i = m; i-- > 0;) {
        for (size_t j = i+1; j < m; ++j) b[i] -= a[j*m+i]*b[j];
        b[i] /= a[i*m+i];
    }
    return true;
}

inline size_t moment_count(int p) {
    size_t count = size_t(p)*p*(p+1);
    if (count > size_t(std::numeric_limits<int>::max()))
        throw std::length_error("tangent moment grid exceeds CUDA launch range");
    return count;
}

struct TangentSolve {
    CM& c;
    Buf hx, direction, active, dual_device, moment_device;
    std::vector<SymEntry> basis;
    std::vector<double> dual, dense_dual, moments;
    double previous_t = 0.0;

    explicit TangentSolve(CM& ctx) : c(ctx), hx(c.N), direction(c.N), active(c.N),
        dual_device(size_t(c.p)*c.p), moment_device(moment_count(c.p)),
        dense_dual(size_t(c.p)*c.p), moments(moment_count(c.p)) {
        for (int col = 0; col < c.p; ++col)
            for (int row = 0; row <= col; ++row)
                basis.push_back({row,col,row == col ? 1.0 : 1.0/std::sqrt(2.0)});
        dual.assign(basis.size(), 0.0);
    }

    void evaluate(const double* x, double t, const std::vector<double>& coords,
                  bool derivative, std::vector<double>& residual) {
        for (size_t a = 0; a < basis.size(); ++a) {
            auto e = basis[a];
            dense_dual[e.i+c.p*e.j] = dense_dual[e.j+c.p*e.i] = coords[a]*e.weight;
        }
        ck(cudaMemcpy(dual_device.d,dense_dual.data(),c.p*c.p*sizeof(double),cudaMemcpyHostToDevice));
        tangent_direction<<<1+(c.N-1)/128,128>>>(x,hx.d,dual_device.d,direction.d,
                                                  active.d,c.n,c.p,t,t*c.mu);
        ck(cudaGetLastError());
        int count = derivative ? static_cast<int>(moments.size()) : c.p*c.p;
        tangent_moments<<<count,128>>>(x,direction.d,active.d,moment_device.d,c.n,c.p);
        ck(cudaGetLastError());
        ck(cudaMemcpy(moments.data(),moment_device.d,count*sizeof(double),cudaMemcpyDeviceToHost));
        pack_symmetric(residual);
    }

    void pack_symmetric(std::vector<double>& result) const {
        for (size_t a = 0; a < basis.size(); ++a) {
            auto e = basis[a];
            result[a] = moments[e.i+c.p*e.j];
            if (e.i != e.j)
                result[a] = e.weight*(result[a] + moments[e.j+c.p*e.i]);
        }
    }

    void cold_start(const double* x, double t) {
        initial_subgradient<<<1+(c.N-1)/128,128>>>(x,hx.d,direction.d,c.N,t,c.mu);
        ck(cudaGetLastError());
        const int count = c.p*c.p;
        tangent_moments<<<count,128>>>(x,direction.d,active.d,moment_device.d,c.n,c.p);
        ck(cudaGetLastError());
        ck(cudaMemcpy(moments.data(),moment_device.d,count*sizeof(double),cudaMemcpyDeviceToHost));
        pack_symmetric(dual);
    }

    double gram(int column, int i, int j) const {
        return moments[c.p*c.p + column*c.p*c.p + i + c.p*j];
    }

    double derivative_entry(SymEntry a, SymEntry b) const {
        double value = 0.0;
        if (a.j == b.j) value += gram(a.j,a.i,b.i);
        if (b.i != b.j && a.j == b.i) value += gram(a.j,a.i,b.j);
        if (a.i != a.j && a.i == b.j) value += gram(a.i,a.j,b.i);
        if (a.i != a.j && b.i != b.j && a.i == b.i) value += gram(a.i,a.j,b.j);
        return a.weight*b.weight*value;
    }

    // The gradient is sym(X^T D). Along a descent ray its directional
    // derivative increases monotonically. Bracketing its zero can traverse
    // an interval on which shrinkage makes the active Jacobian singular.
    bool newton(const double* x, double t, double tolerance) {
        size_t m = basis.size();
        std::vector<double> residual(m), candidate(m), next_residual(m), delta(m);
        std::vector<double> jacobian(m*m);
        for (int inner = 0; inner < 160; ++inner) {
            evaluate(x,t,dual,true,residual);
            double squared = small_dot(residual,residual);
            if (!std::isfinite(squared)) return false;
            if (squared <= tolerance*tolerance) return true;
            double damping = std::min(1e-4,std::max(2e-15,1e-3*std::sqrt(squared)));
            for (size_t i = 0; i < m; ++i) {
                for (size_t j = 0; j <= i; ++j)
                    jacobian[i*m+j] = derivative_entry(basis[i],basis[j]);
                jacobian[i*m+i] += damping;
                delta[i] = -residual[i];
            }
            if (!cholesky_solve(jacobian,delta))
                for (size_t i = 0; i < m; ++i) delta[i] = -residual[i];
            double slope = small_dot(residual,delta);
            if (!(slope < 0.0) || !std::isfinite(slope)) {
                for (size_t i = 0; i < m; ++i) delta[i] = -residual[i];
                slope = -squared;
            }
            double alpha = 1.0, lo = 0.0, hi = 0.0, slope_lo = slope, slope_hi = 0.0;
            bool accepted = false;
            for (int search = 0; search < 120; ++search) {
                for (size_t i = 0; i < m; ++i) candidate[i] = dual[i] + alpha*delta[i];
                evaluate(x,t,candidate,false,next_residual);
                double next_squared = small_dot(next_residual,next_residual);
                if (!std::isfinite(next_squared)) return false;
                if (next_squared <= tolerance*tolerance) {
                    dual.swap(candidate);  // direction.d is already evaluated at candidate.
                    return true;
                }
                const double next_slope = small_dot(next_residual,delta);
                if (std::abs(next_slope) <= -0.05*slope) {
                    accepted = true;
                    break;
                }
                if (next_slope > 0.0) {
                    hi = alpha;
                    slope_hi = next_slope;
                } else {
                    lo = alpha;
                    slope_lo = next_slope;
                }
                if (hi == 0.0) {
                    alpha *= 2.0;
                    continue;
                }
                const double width = hi - lo;
                if (width <= 1e-14*hi) {
                    accepted = true;
                    break;
                }
                const double fraction = std::clamp(-slope_lo/(slope_hi-slope_lo),0.1,0.9);
                alpha = lo + width*fraction;
            }
            if (!accepted) return false;
            dual.swap(candidate);
        }
        return false;
    }

    bool solve(const double* x, double t, bool warm, double tolerance) {
        c.hx(x,hx.d);
        const bool reuse = warm && previous_t > 0.0;
        if (reuse) {
            for (double& v : dual) v *= t/previous_t;
        } else {
            cold_start(x,t);
        }
        previous_t = t;
        if (newton(x,t,tolerance)) return true;
        // Retry from an independent initialization if this individual
        // multiplier trajectory becomes numerically unresolved.
        if (reuse) cold_start(x,t);
        else std::fill(dual.begin(),dual.end(),0.0);
        return newton(x,t,tolerance);
    }
};
} // namespace cm_manpg

// A fixed reference mapping evaluated identically at feasible outputs of all
// methods: ||D_{1/L}(X)||_F / ((1/L)*sqrt(p)). Cold-start its multipliers.
struct ManPGVerifier {
    CM& c;
    cm_manpg::TangentSolve tangent;
    explicit ManPGVerifier(CM& ctx) : c(ctx), tangent(ctx) {}
    double evaluate(const double* x) {
        double t = 1.0/c.L;
        double tol = std::max(5e-15,2e-11*std::min(t,1.0))*std::sqrt(double(c.p));
        if (!tangent.solve(x,t,false,tol))
            throw std::runtime_error("fixed-step tangent stationarity check failed");
        return std::sqrt(c.dot(tangent.direction.d,tangent.direction.d))/(t*std::sqrt(double(c.p)));
    }
};

inline double common_kkt(CM& c, const double* x) {
    ManPGVerifier verifier(c);
    return verifier.evaluate(x);
}

struct ManPG {
    CM& c;
    cm_manpg::TangentSolve tangent;
    Buf x, raw_trial, retracted;
    double t, value;
    int backtracks = 0;
    const char* failure = "";

    ManPG(CM& ctx,const double* initial) : c(ctx), tangent(ctx), x(c.N),
        raw_trial(c.N), retracted(c.N), t(1.0/c.L), value(0.0) {
        ck(cudaMemcpy(x.d,initial,c.N*sizeof(double),cudaMemcpyDeviceToDevice));
        value = c.obj(x.d);
    }

    const double* point() const { return x.d; }

    bool step() {
        // Bound the tangent equality error below the requested outer accuracy.
        double tol = std::max(1e-14,1e-9*std::min(t,1.0))*std::sqrt(double(c.p));
        if (!tangent.solve(x.d,t,true,tol)) {
            failure = "tangent Newton solve stalled";
            return false;
        }
        double squared = c.dot(tangent.direction.d,tangent.direction.d);
        for (int back = 0; back < 30; ++back) {
            double alpha = std::ldexp(1.0,-back);
            cm_manpg::tangent_trial<<<1+(c.N-1)/128,128>>>(x.d,tangent.direction.d,
                                                           raw_trial.d,alpha,c.N);
            ck(cudaGetLastError());
            c.polar(raw_trial.d,retracted.d);
            double trial = c.obj(retracted.d);
            double roundoff = 16.0*std::numeric_limits<double>::epsilon()*
                              std::max(1.0,std::fabs(value));
            if (std::isfinite(trial) && trial <= value - 0.5*alpha*squared/t + roundoff) {
                ck(cudaMemcpy(x.d,retracted.d,c.N*sizeof(double),cudaMemcpyDeviceToDevice));
                value = trial;
                backtracks += back;
                t = back == 0 ? 1.01*t : std::max(1.0/c.L,t/1.01);
                return true;
            }
        }
        failure = "Armijo search stalled";
        return false;
    }
};
