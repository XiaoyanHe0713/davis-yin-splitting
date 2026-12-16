#pragma once

// Include after riem.cuh. Keep the original inner map, history and retraction.
namespace cm_certificate {

// The shifted shrinkage dual is (Z-U)/gamma = clip((X+Z)/gamma, -mu, mu).
// Compute its Fenchel defect with a product that stays nonnegative near ties.
__global__ void lower_model(const double* x, const double* z, const double* v,
                            const double* hx, const double* hv, double gamma,
                            double sigma, double mu, int size, double* gradient,
                            double* defect) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= size) return;
    const double dual = fmin(mu, fmax(-mu, (x[i]+z[i])/gamma));
    const double y = x[i]+v[i];
    defect[i] = (y >= 0 ? mu-dual : mu+dual)*fabs(y);
    gradient[i] = 2.0*(hx[i]+hv[i]) + sigma*v[i] + dual;
}

// One block per scalar. Compute m_X(0)-m_X(V) without subtracting two nearly
// equal objective values. Delta is the composite Armijo prediction.
__global__ void check_sums(const double* x, const double* u, const double* v,
                           const double* hx, const double* hv, const double* defect,
                           const double* projected, double sigma, double mu, int size,
                           double* out) {
    __shared__ double sums[cm_riem::reduce_threads];
    const int feature = blockIdx.x;
    double sum = 0.0;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        const double d = v[i];
        if (feature == 0) {
            sum += defect[i] + projected[i]*projected[i]/(2.0*sigma);
        } else if (feature == 1) {
            sum += d * (hv[i] + 0.5*sigma*d);
        } else if (feature == 2) {
            const double xi = x[i], y = xi+d;
            const double change = (xi >= 0 && y >= 0) ? d :
                                  (xi <= 0 && y <= 0) ? -d : fabs(y)-fabs(xi);
            sum += 2.0*hx[i]*d + mu*change;
        } else {
            sum += (u[i]-d)*(u[i]-d);
        }
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = cm_riem::reduce_threads/2; stride; stride /= 2) {
        if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[feature] = sums[0];
}
}  // namespace cm_certificate

struct Certified : Riem {
    static constexpr double theta = 1.0;
    static constexpr int inner_limit = 2048;
    long long certificate_checks = 0;
    double max_accepted_ratio = 0.0, last_error = 0.0, last_drop = 0.0;
    Buf totals;

    Certified(CM& ctx, const double* start, bool accelerated)
        : Riem(ctx,start,accelerated), totals(4) {}

    struct Check {
        double error, drop, delta, gap2;
    };

    // Call after computing hx = HX and map(z). The linear minorant of the
    // l1 term with slope dual is valid everywhere. Its regularized smooth
    // model is sigma-strongly convex on the tangent space, so its suboptimality
    // at V is bounded by ||P_X gradient||^2 / (2 sigma). Add the defect at V.
    Check certificate() {
        ++certificate_checks;
        const int blocks = cm_split::grid(c.N);
        // Reuse trial as HV, w as the model gradient, xu as pointwise defects,
        // and direction as the projected gradient until a direction is accepted.
        c.hx(v.d,trial.d);
        cm_certificate::lower_model<<<blocks,cm_split::block>>>(
            x.d,z.d,v.d,hx.d,trial.d,gamma,sigma,c.mu,c.N,w.d,xu.d);
        const double one = 1.0, zero = 0.0;
        cm_check_blas(cublasDgemm(c.blas,CUBLAS_OP_T,CUBLAS_OP_N,c.p,c.p,c.n,
                                  &one,x.d,c.n,w.d,c.n,&zero,xtw.d,c.p));
        cm_riem::tangent_projection<<<blocks,cm_split::block>>>(
            x.d,w.d,xtw.d,direction.d,c.n,c.p);
        cm_certificate::check_sums<<<4,cm_riem::reduce_threads>>>(
            x.d,u.d,v.d,hx.d,trial.d,xu.d,direction.d,sigma,c.mu,c.N,totals.d);
        ck(cudaGetLastError());
        double values[4];
        ck(cudaMemcpy(values,totals.d,sizeof(values),cudaMemcpyDeviceToHost));
        last_error = values[0];
        last_drop = -values[2] - values[1];
        if (!std::isfinite(last_drop) || !std::isfinite(last_error) ||
            !std::isfinite(values[3]) || last_error < 0)
            throw std::runtime_error("invalid tangent subproblem certificate");
        return {last_error,last_drop,values[2],values[3]};
    }

    bool step() {
        ck(cudaMemsetAsync(z.d,0,c.N*sizeof(double)));
        if (aa) ck(cudaMemsetAsync(history.d,0,size_t(cm_split::gram_dim)*c.N*sizeof(double)));
        c.hx(x.d,hx.d);
        double first_gap2 = 0.0;
        for (int k=0; k<inner_limit; ++k) {
            map(z.d);
            ++inner_rounds;
            const int round = k+1;
            double gap2 = 0.0;
            if (round <= 2 || round%4 == 0) {
                const Check test = certificate();
                if (test.drop > 0 && test.error <= theta*test.drop && test.delta < 0) {
                    cm_split::copy_device(direction.d,v.d,c.N);
                    return line_search(test);
                }
                gap2 = test.gap2;
                if (k==0) first_gap2 = gap2;
            } else if (aa && k < mix_window) {
                // Only the AA eligibility check needs a residual between checks.
                cm_riem::metrics<<<3,cm_riem::reduce_threads>>>(
                    x.d,hx.d,u.d,v.d,c.mu,c.N,metric_buffer.d);
                ck(cudaMemcpy(&gap2,metric_buffer.d,sizeof(double),cudaMemcpyDeviceToHost));
                if (!std::isfinite(gap2)) throw std::runtime_error("nonfinite inner residual");
            }
            if (round < inner_limit) advance(k,gap2,first_gap2);
        }
        ++inner_cap_hits;
        failure = "inner cap without a certified relative model decrease";
        return false;
    }

private:
    bool line_search(const Check& test) {
        const double slack = 16*std::numeric_limits<double>::epsilon()
                             * std::max(1.0,std::fabs(value));
        for (int back=0; back<30; ++back) {
            const double alpha = std::ldexp(1.0,-back);
            cm_riem::trial_frame<<<cm_split::grid(c.N),cm_split::block>>>(
                x.d,direction.d,alpha,trial.d,c.N);
            c.polar(trial.d,retracted.d);
            const double next = c.obj(retracted.d);
            if (std::isfinite(next) && next <= value + 1e-4*alpha*test.delta + slack) {
                cm_split::copy_device(x.d,retracted.d,c.N);
                value = next;
                max_accepted_ratio = std::max(max_accepted_ratio,test.error/test.drop);
                return true;
            }
            ++backtracks;
        }
        failure = "polar Armijo search stalled";
        return false;
    }
};

