#include "core.cuh"
#include "split.cuh"
#include "manpg.cuh"
#include "riem.cuh"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void near(double observed, double expected, double tolerance, const char* label) {
    if (!std::isfinite(observed) || std::abs(observed - expected) > tolerance)
        throw std::runtime_error(std::string(label) + ": got " + std::to_string(observed)
                                 + ", expected " + std::to_string(expected));
}

std::vector<double> download(const double* data, int count) {
    std::vector<double> result(count);
    ck(cudaMemcpy(result.data(), data, size_t(count)*sizeof(double), cudaMemcpyDeviceToHost));
    return result;
}

void upload(const std::vector<double>& host, Buf& device) {
    ck(cudaMemcpy(device.d, host.data(), host.size()*sizeof(double), cudaMemcpyHostToDevice));
}

// Many entries lie inside the shrinkage dead zone, while the full-rank
// tangent projector couples the two columns through its off-diagonal Gram.
void arbitrary_map() {
    constexpr int n = 7, p = 2, size = n*p;
    CM c(n,p,0.21);
    const double gamma = 1/(c.L+1);
    std::vector<double> x(size), w(size), u(size), s(size), reflected(size), gram(p*p);
    for (int i=0; i<n; ++i) {
        x[i] = 1/std::sqrt(double(n));
        x[n+i] = std::sqrt(2./n)*std::cos(2*std::acos(-1.)*i/n);
    }
    for (int k=0; k<size; ++k) {
        w[k] = 0.49*std::sin(0.73*(k+1)) - 0.07;
        double a = x[k]+w[k];
        s[k] = std::copysign(std::max(0.,std::abs(a)-gamma*c.mu),a);
        u[k] = s[k]-x[k];
    }
    for (int j=0; j<p; ++j) for (int i=0; i<n; ++i) {
        int k = i+j*n;
        double grad = std::pow(n/50.,2)*(2*s[k]-s[(i+1)%n+j*n]-s[(i+n-1)%n+j*n]) + u[k];
        reflected[k] = 2*u[k]-w[k]-gamma*grad;
    }
    for (int j=0; j<p; ++j) for (int l=0; l<p; ++l)
        for (int i=0; i<n; ++i) gram[l+p*j] += x[i+n*l]*reflected[i+n*j];
    Buf input(size), state(size);
    upload(x,input); upload(w,state);
    Riem solver(c,input.d,false);
    solver.map(state.d);
    auto got_u = download(solver.u.d,size), got_v = download(solver.v.d,size);
    for (int j=0; j<p; ++j) for (int i=0; i<n; ++i) {
        double v = reflected[i+n*j];
        for (int l=0;l<p;++l) v -= 0.5*x[i+n*l]*(gram[l+p*j]+gram[j+p*l]);
        near(got_u[i+n*j],u[i+n*j],3e-13,"shifted shrink");
        near(got_v[i+n*j],v,5e-13,"tangent projected forward reflection");
    }
}

// At mu=0, x=(constant+Nyquist)/sqrt(2) lies in a two-mode invariant plane.
// Its tangent model has exact minimizer D=[L/(2+L)] (constant-Nyquist)/sqrt(2).
void two_mode_tangent_solve(bool accelerate) {
    constexpr int n=16;
    CM c(n,1,0);
    std::vector<double> x(n), y(n);
    for (int i=0;i<n;++i) {
        const double sign = i%2 ? -1. : 1.;
        x[i]=(1+sign)/std::sqrt(2.*n);
        y[i]=(1-sign)/std::sqrt(2.*n);
    }
    Buf initial(n);
    upload(x,initial);
    Riem solver(c,initial.d,accelerate);
    const double before = c.obj(initial.d);
    if (!solver.step()) throw std::runtime_error("two-mode step failed: "+solver.failure);
    const auto d = download(solver.direction.d,n);
    const double exact = c.L/(2+c.L);
    double err=0, tangent_error=0;
    for (int i=0;i<n;++i) {
        err += std::pow(d[i]-exact*y[i],2);
        tangent_error += x[i]*d[i];
    }
    near(tangent_error,0,2e-13,"two-mode direction tangency");
    near(std::sqrt(err)/exact,0,0.10,"relative two-mode direction error");
    near(c.feasibility(solver.point()),0,5e-13,"outer polar feasibility");
    if (!(c.obj(solver.point()) < before-1e-6))
        throw std::runtime_error("two-mode outer step failed to lower the kinetic energy");
}
}

int main() {
    try {
        arbitrary_map();
        two_mode_tangent_solve(false);
        two_mode_tangent_solve(true);
        std::cout << "Riemannian GPU checks passed: shifted nonsmooth map, full tangent projection, "
                     "two-mode analytic direction, energy decrease and feasibility for both solvers.\n";
    } catch(const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
