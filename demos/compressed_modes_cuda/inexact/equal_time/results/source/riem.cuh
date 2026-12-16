#pragma once

// Include core.cuh and split.cuh first. All n-by-p arrays stay on the GPU.
namespace cm_riem {

__global__ void shifted_shrink(const double* x, const double* z, double threshold,
                               double* u, double* xu, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const double a = x[i] + z[i];
    // This is soft(X+Z) - X, avoiding subtraction of nearby active values.
    if (a > threshold) u[i] = z[i] - threshold;
    else if (a < -threshold) u[i] = z[i] + threshold;
    else u[i] = -x[i];
    xu[i] = cm_split::soft(a, threshold);
}

__global__ void reflect(const double* z, const double* u, double* hxu,
                        double gamma, double sigma, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size)
        hxu[i] = 2*u[i] - z[i] - gamma*(2*hxu[i] + sigma*u[i]);
}

__global__ void tangent_projection(const double* x, const double* w,
                                   const double* xtw, double* v, int n, int p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*p) return;
    int row = i % n, col = i/n;
    double val = w[i];
    for (int k = 0; k < p; ++k)
        val -= x[row+k*n] * (0.5*(xtw[k+col*p]+xtw[col+k*p]));
    v[i] = val;
}

// One reduction each for squared fixed-point residual, squared tangent step,
// and the composite change used by the Riemannian line search.
constexpr int reduce_threads = 128;
__global__ void metrics(const double* x, const double* hx, const double* u,
                        const double* v, double mu, int size, double* out) {
    __shared__ double partial[reduce_threads];
    const int feature = blockIdx.x;
    double sum = 0.0;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        double d = v[i];
        if (feature == 0) sum += (u[i]-d)*(u[i]-d);
        else if (feature == 1) sum += d*d;
        else {
            const double xi = x[i], trial = xi+d;
            const double change = (xi >= 0.0 && trial >= 0.0) ? d :
                                  (xi <= 0.0 && trial <= 0.0) ? -d :
                                  fabs(trial)-fabs(xi);
            sum += 2.0*hx[i]*d + mu*change;
        }
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = reduce_threads/2; stride; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x+stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[feature] = partial[0];
}

__global__ void trial_frame(const double* x, const double* direction, double alpha,
                            double* trial, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) trial[i] = x[i] + alpha*direction[i];
}
} // namespace cm_riem

struct Riem {
    static constexpr double sigma = 1.0;
    static constexpr double residual_ratio = 0.05;
    static constexpr int inner_limit = 2048;
    static constexpr int mix_window = 48;
    CM& c;
    const bool aa;
    const double gamma;
    Buf x, z, u, v, xu, w, hx, xtw, metric_buffer, direction, trial, retracted;
    Buf previous_z, previous_g, history, history_gram;
    double value;
    long long inner_rounds = 0, aa_accepted = 0, aa_rejected = 0, backtracks = 0;
    long long inner_cap_hits = 0, inner_cap_accepted = 0;
    std::string failure;

    Riem(CM& ctx, const double* start, bool accelerated)
        : c(ctx), aa(accelerated), gamma(1.0/(ctx.L+sigma)),
          x(c.N), z(c.N), u(c.N), v(c.N), xu(c.N), w(c.N), hx(c.N),
          xtw(size_t(c.p)*c.p), metric_buffer(3), direction(c.N), trial(c.N), retracted(c.N),
          previous_z(aa ? c.N : 0), previous_g(aa ? c.N : 0),
          history(aa ? size_t(cm_split::gram_dim)*c.N : 0),
          history_gram(aa ? cm_split::gram_dim*cm_split::gram_dim : 0) {
        cm_split::copy_device(x.d, start, c.N);
        value = c.obj(x.d);
    }

    const double* point() const { return x.d; }

    // U = prox_{gamma mu ||X+.||_1}(state), V = P_T(2U-state-gamma grad(U)).
    // The unaccelerated operator on the ambient inner state is state + V - U.
    void map(const double* state) {
        const int blocks = cm_split::grid(c.N);
        cm_riem::shifted_shrink<<<blocks,cm_split::block>>>(x.d,state,gamma*c.mu,u.d,xu.d,c.N);
        c.hx(xu.d,w.d);
        cm_riem::reflect<<<blocks,cm_split::block>>>(state,u.d,w.d,gamma,sigma,c.N);
        const double one = 1.0, zero = 0.0;
        cm_check_blas(cublasDgemm(c.blas,CUBLAS_OP_T,CUBLAS_OP_N,c.p,c.p,c.n,&one,
                                  x.d,c.n,w.d,c.n,&zero,xtw.d,c.p));
        cm_riem::tangent_projection<<<blocks,cm_split::block>>>(x.d,w.d,xtw.d,v.d,c.n,c.p);
        ck(cudaGetLastError());
    }

    // Regularized type-II Anderson in the current tangent subproblem's ambient
    // state space. No secants are transported between different outer frames.
    void advance(int k, double gap2, double first_gap2) {
        using namespace cm_split;
        const int blocks = grid(c.N);
        if (aa && k < mix_window) {
            int slot = k ? (k-1)%depth : 0;
            record<<<blocks,block>>>(z.d,u.d,v.d,previous_z.d,previous_g.d,
                                     history.d,slot,k>0,c.N);
            if (k>0) {
                bool eligible = gap2 <= first_gap2;
                Coefficients q{};
                int m = std::min(k, depth);
                if (eligible) {
                    double gram[gram_dim*gram_dim];
                    const double one = 1.0, zero = 0.0;
                    cm_check_blas(cublasDgemm(c.blas,CUBLAS_OP_T,CUBLAS_OP_N,
                                  gram_dim,gram_dim,c.N,&one,history.d,c.N,history.d,c.N,
                                  &zero,history_gram.d,gram_dim));
                    ck(cudaMemcpy(gram,history_gram.d,sizeof(gram),cudaMemcpyDeviceToHost));
                    eligible = fit(gram,m,q);
                    double norm2 = 0;
                    for (int j=0; j<m; ++j) norm2 += q.value[j]*q.value[j];
                    eligible = eligible && norm2 <= 100.0;
                }
                if (eligible) {
                    mix<<<blocks,block>>>(z.d,history.d,q,m,c.N);
                    ck(cudaGetLastError());
                    ++aa_accepted;
                    return;
                }
                ++aa_rejected;
            }
        }
        ordinary_update<<<blocks,block>>>(z.d,u.d,v.d,c.N);
        ck(cudaGetLastError());
    }

    bool step() {
        ck(cudaMemsetAsync(z.d,0,c.N*sizeof(double)));
        if (aa) ck(cudaMemsetAsync(history.d,0,size_t(cm_split::gram_dim)*c.N*sizeof(double)));
        c.hx(x.d,hx.d);
        double first_gap2 = 0.0, predicted = 0.0;
        bool qualified = false;
        for (int k=0; k<inner_limit; ++k) {
            map(z.d);
            ++inner_rounds;
            cm_riem::metrics<<<3,cm_riem::reduce_threads>>>(x.d,hx.d,u.d,v.d,c.mu,c.N,metric_buffer.d);
            double metric[3];
            ck(cudaMemcpy(metric,metric_buffer.d,sizeof(metric),cudaMemcpyDeviceToHost));
            const double gap2 = metric[0], squared = metric[1], delta = metric[2];
            if (!std::isfinite(gap2) || !std::isfinite(squared) || !std::isfinite(delta))
                throw std::runtime_error("nonfinite tangent DYS model metric");
            if (k==0) first_gap2 = gap2;
            const bool descent = squared > 0 && delta < 0 && delta <= -0.25*sigma*squared;
            qualified = descent && gap2 <= residual_ratio*residual_ratio*first_gap2;
            if (descent && (qualified || delta < predicted)) {
                cm_split::copy_device(direction.d,v.d,c.N);
                predicted = delta;
            }
            if (qualified) break;
            if (k+1<inner_limit) advance(k,gap2,first_gap2);
        }
        if (!qualified) ++inner_cap_hits;
        if (!(predicted < 0)) {
            failure = "inner cap with no certified tangent descent direction";
            return false;
        }
        const double slack = 16*std::numeric_limits<double>::epsilon()
                             * std::max(1.0,std::fabs(value));
        for (int back=0; back<30; ++back) {
            const double alpha = std::ldexp(1.0,-back);
            cm_riem::trial_frame<<<cm_split::grid(c.N),cm_split::block>>>(
                x.d,direction.d,alpha,trial.d,c.N);
            c.polar(trial.d,retracted.d);
            double next = c.obj(retracted.d);
            if (std::isfinite(next) && next <= value + 1e-4*alpha*predicted + slack) {
                cm_split::copy_device(x.d,retracted.d,c.N);
                value = next;
                if (!qualified) ++inner_cap_accepted;
                return true;
            }
            ++backtracks;
        }
        failure = "polar Armijo search stalled";
        return false;
    }
};

