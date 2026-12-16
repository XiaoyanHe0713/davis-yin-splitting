// FP64 balanced transport with a smooth graph penalty on RGB displacements.
// Device arrays are contiguous and row-major. The caller owns the workspace.
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

struct Problem {
    int m, n;
    double mu, lambda, delta;
    const double *cost, *a, *b, *source, *target;
    const int *offset, *neighbor;
    const double *weight;
};

struct Workspace {
    double *row, *col, *mean, *partials, *displacement, *factor;
};

namespace {
constexpr int warp = 32;
constexpr int threads = 128;
constexpr int warps = threads / warp;
constexpr int chunk_rows = 64;

int ceil_div(int x, int y) { return 1 + (x - 1) / y; }

__device__ double warp_sum(double value) {
    for (int stride = 16; stride > 0; stride >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, stride);
    return value;
}

// Only thread zero uses the result. Each concurrent use gets its own shared array.
__device__ double block_sum(double value, double *scratch) {
    int lane = threadIdx.x % warp, group = threadIdx.x / warp;
    value = warp_sum(value);
    if (lane == 0) scratch[group] = value;
    __syncthreads();
    if (group == 0) value = warp_sum(lane < warps ? scratch[lane] : 0.0);
    return value;
}

__global__ void marginal_sums(Problem p, Workspace w, const double *z, int tiles) {
    const int task = blockIdx.x;
    __shared__ double scratch[threads];
    if (task < p.m) {
        const size_t base = static_cast<size_t>(task) * p.n;
        double sum = 0.0;
        for (int j = threadIdx.x; j < p.n; j += threads) sum += z[base + j];
        sum = block_sum(sum, scratch);
        if (threadIdx.x == 0) w.row[task] = (p.a[task] - sum) / p.n;
        return;
    }
    const int tile = task - p.m, chunk = tile / tiles;
    const int lane = threadIdx.x % warp, group = threadIdx.x / warp;
    const int j = tile % tiles * warp + lane;
    double sum = 0.0;
    if (j < p.n) {
        const int first = chunk * chunk_rows;
        for (int offset = group; offset < chunk_rows && first + offset < p.m; offset += warps)
            sum += z[static_cast<size_t>(first + offset) * p.n + j];
    }
    scratch[threadIdx.x] = sum;
    __syncthreads();
    if (group == 0 && j < p.n) {
        double total = 0.0;
        for (int g = 0; g < warps; ++g) total += scratch[g * warp + lane];
        w.partials[static_cast<size_t>(chunk) * p.n + j] = total;
    }
}

__global__ void finish_projection(Problem p, Workspace w, int chunks) {
    if (blockIdx.x == 0) {
        __shared__ double scratch[warps];
        double sum = 0.0;
        for (int i = threadIdx.x; i < p.m; i += threads) sum += w.row[i];
        sum = block_sum(sum, scratch);
        if (threadIdx.x == 0) *w.mean = sum / p.m;
        return;
    }
    const int j = (blockIdx.x - 1) * threads + threadIdx.x;
    if (j < p.n) {
        double sum = 0.0;
        for (int k = 0; k < chunks; ++k) sum += w.partials[static_cast<size_t>(k) * p.n + j];
        w.col[j] = (p.b[j] - sum) / p.m;
    }
}

template<bool project>
__global__ void displacements(Problem p, Workspace w, const double *input) {
    const int i = blockIdx.x;
    const size_t start = static_cast<size_t>(i) * p.n;
    const double row_correction = project ? w.row[i] - *w.mean : 0.0;
    double r = 0.0, g = 0.0, b = 0.0;
    for (int j = threadIdx.x; j < p.n; j += threads) {
        double x = input[start + j];
        if (project) x += row_correction + w.col[j];
        r += x * p.target[3*j]; g += x * p.target[3*j+1]; b += x * p.target[3*j+2];
    }
    __shared__ double sums[3][warps];
    r = block_sum(r, sums[0]); g = block_sum(g, sums[1]); b = block_sum(b, sums[2]);
    if (threadIdx.x == 0) {
        w.displacement[3*i]   = r / p.a[i] - p.source[3*i];
        w.displacement[3*i+1] = g / p.a[i] - p.source[3*i+1];
        w.displacement[3*i+2] = b / p.a[i] - p.source[3*i+2];
    }
}

// Both endpoints list each undirected edge. Each node computes its own derivative
// with a fixed summation order and without atomics.
__global__ void graph_factors(Problem p, Workspace w) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= p.m) return;
    double vr = 0.0, vg = 0.0, vb = 0.0;
    for (int edge = p.offset[i]; edge < p.offset[i+1]; ++edge) {
        int k = p.neighbor[edge];
        double r = w.displacement[3*i] - w.displacement[3*k];
        double g = w.displacement[3*i+1] - w.displacement[3*k+1];
        double b = w.displacement[3*i+2] - w.displacement[3*k+2];
        double scale = p.weight[edge] / sqrt(p.delta*p.delta + r*r + g*g + b*b);
        vr += scale*r; vg += scale*g; vb += scale*b;
    }
    double scale = p.lambda / p.a[i];
    w.factor[3*i] = scale*vr; w.factor[3*i+1] = scale*vg; w.factor[3*i+2] = scale*vb;
}

__device__ double gradient_entry(Problem p, Workspace w, size_t k, int i, int j, double x) {
    double g = p.cost[k] + p.mu*x;
    if (p.lambda != 0.0) {
        for (int c = 0; c < 3; ++c) g += w.factor[3*i+c] * p.target[3*j+c];
    }
    return g;
}

template<bool dys>
__global__ void apply_gradient(Problem p, Workspace w, const double *input,
                               double *z, double *output, double gamma) {
    const size_t k = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (k >= static_cast<size_t>(p.m) * p.n) return;
    const int i = static_cast<int>(k / p.n), j = static_cast<int>(k % p.n);
    if (dys) {
        double correction = (w.row[i] - *w.mean) + w.col[j];
        double x = z[k] + correction;
        double g = gradient_entry(p, w, k, i, j, x);
        double y = fmax(0.0, (x + correction) - gamma*g);
        z[k] = y - correction;
        if (output) output[k] = y;
    } else {
        output[k] = gradient_entry(p, w, k, i, j, input[k]);
    }
}

template<bool project>
void graph_terms(Problem p, Workspace w, const double *input, cudaStream_t stream) {
    if (p.lambda == 0.0) return;
    displacements<project><<<p.m, threads, 0, stream>>>(p, w, input);
    graph_factors<<<ceil_div(p.m, threads), threads, 0, stream>>>(p, w);
}

int entry_blocks(Problem p) {
    return static_cast<int>((static_cast<size_t>(p.m) * p.n + threads - 1) / threads);
}

int finish(cudaStream_t stream) {
    cudaError_t launch = cudaGetLastError();
    cudaError_t complete = cudaStreamSynchronize(stream);
    return launch == cudaSuccess ? complete : launch;
}
}

extern "C" int graph_gradient(const Problem *p, const Workspace *w, const double *plan,
                              double *out, void *stream_ptr) {
    auto stream = static_cast<cudaStream_t>(stream_ptr);
    graph_terms<false>(*p, *w, plan, stream);
    apply_gradient<false><<<entry_blocks(*p), threads, 0, stream>>>(*p, *w, plan, nullptr, out, 0.0);
    return finish(stream);
}

extern "C" int graph_dys(const Problem *p, const Workspace *w, double *z, double *out,
                         int steps, double gamma, void *stream_ptr) {
    auto stream = static_cast<cudaStream_t>(stream_ptr);
    int chunks = ceil_div(p->m, chunk_rows), tiles = ceil_div(p->n, warp);
    for (int step = 0; step < steps; ++step) {
        marginal_sums<<<p->m + chunks * tiles, threads, 0, stream>>>(*p, *w, z, tiles);
        finish_projection<<<1 + ceil_div(p->n, threads), threads, 0, stream>>>(*p, *w, chunks);
        graph_terms<true>(*p, *w, z, stream);
        double *last = step == steps - 1 ? out : nullptr;
        apply_gradient<true><<<entry_blocks(*p), threads, 0, stream>>>(*p, *w, nullptr, z, last, gamma);
    }
    return finish(stream);
}
