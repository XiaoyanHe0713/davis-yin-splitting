// Fixed-budget Davis--Yin and Douglas--Rachford splitting for quadratic transport.
// All matrices are contiguous, row-major FP32 device arrays on the active device.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

using std::size_t;
constexpr unsigned threads = 256;
constexpr unsigned warp = 32;
constexpr unsigned warps_per_block = threads / warp;
constexpr unsigned rows_per_chunk = 64;

size_t ceil_div(size_t count, size_t divisor) {
    return count / divisor + (count % divisor != 0);
}

unsigned grid_size(size_t tasks) {
    return static_cast<unsigned>(std::min<size_t>(tasks, 65535));
}

// Compensate serial FP32 sums; parallel partial sums are combined in trees.
struct Accumulator {
    float value = 0.0f;
    float lost = 0.0f;

    __device__ void add(float x) {
        const float adjusted = __fsub_rn(x, lost);
        const float next = __fadd_rn(value, adjusted);
        lost = __fsub_rn(__fsub_rn(next, value), adjusted);
        value = next;
    }
};

__device__ float warp_sum(float value) {
    for (int offset = warp / 2; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

// Thread zero receives the result. Every thread must participate.
__device__ float block_sum(float value, float *shared) {
    const unsigned lane = threadIdx.x % warp;
    const unsigned group = threadIdx.x / warp;
    value = warp_sum(value);
    if (lane == 0) shared[group] = value;
    __syncthreads();
    if (group == 0) {
        value = lane < warps_per_block ? shared[lane] : 0.0f;
        value = warp_sum(value);
    }
    return value;
}

// Independent blocks handle either one complete row or a 64 x 32 column tile.
// Lanes in a warp always read consecutive columns in both cases.
__global__ void reduce_state(const float *z, const float *rows, float *dr,
                             float *column_partials, size_t m, size_t n,
                             size_t column_tiles, size_t tasks) {
    __shared__ float scratch[threads];
    const unsigned lane = threadIdx.x % warp;
    const unsigned group = threadIdx.x / warp;
    for (size_t task = blockIdx.x; task < tasks; task += gridDim.x) {
        Accumulator sum;
        if (task < m) {
            for (size_t j = threadIdx.x; j < n; j += threads)
                sum.add(z[task * n + j]);
            const float total = block_sum(sum.value, scratch);
            if (threadIdx.x == 0)
                dr[task] = (rows[task] - total) / static_cast<float>(n);
        } else {
            const size_t tile = task - m;
            const size_t chunk = tile / column_tiles;
            const size_t j = (tile % column_tiles) * warp + lane;
            const size_t first_row = chunk * rows_per_chunk;
            if (j < n) {
                for (unsigned offset = group; offset < rows_per_chunk; offset += warps_per_block) {
                    const size_t i = first_row + offset;
                    if (i < m) sum.add(z[i * n + j]);
                }
            }
            scratch[threadIdx.x] = sum.value;
            __syncthreads();
            if (group == 0 && j < n) {
                float a = scratch[lane] + scratch[warp + lane];
                float b = scratch[2 * warp + lane] + scratch[3 * warp + lane];
                float c = scratch[4 * warp + lane] + scratch[5 * warp + lane];
                float d = scratch[6 * warp + lane] + scratch[7 * warp + lane];
                column_partials[chunk * n + j] = (a + b) + (c + d);
            }
        }
        __syncthreads();  // A grid-stride block reuses scratch on its next tile.
    }
}

__global__ void finish_corrections(const float *dr, const float *partials,
                                   const float *cols, float *dc, float *grand,
                                   size_t m, size_t n, size_t chunks) {
    if (blockIdx.x == 0) {
        __shared__ float scratch[warps_per_block];
        Accumulator sum;
        for (size_t i = threadIdx.x; i < m; i += threads) sum.add(dr[i]);
        const float total = block_sum(sum.value, scratch);
        if (threadIdx.x == 0) *grand = total / static_cast<float>(m);
        return;
    }
    const size_t first = static_cast<size_t>(blockIdx.x - 1) * threads + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x - 1) * threads;
    for (size_t j = first; j < n; j += stride) {
        Accumulator sum;
        for (size_t chunk = 0; chunk < chunks; ++chunk) sum.add(partials[chunk * n + j]);
        dc[j] = (cols[j] - sum.value) / static_cast<float>(m);
    }
}

template<bool drs, class Index>
__global__ void update_state(float *z, const float *cost, float *output,
                             const float *dr, const float *dc, const float *grand,
                             Index count, Index n, float gamma, float mu, float drs_scale) {
    const Index first = static_cast<Index>(blockIdx.x) * threads + threadIdx.x;
    const Index stride = static_cast<Index>(gridDim.x) * threads;
    for (Index k = first; k < count; k += stride) {
        const Index i = k / n;
        const Index j = k - i * n;
        const float correction = (dr[i] - *grand) + dc[j];
        const float x = z[k] + correction;  // Projection onto both marginal equations.
        const float reflected = x + correction;
        float y;
        if (drs) {
            // Joint prox of the linear cost, quadratic penalty and nonnegativity.
            y = fmaxf(0.0f, fmaf(-gamma, cost[k], reflected)) * drs_scale;
        } else {
            const float gradient = fmaf(mu, x, cost[k]);
            y = fmaxf(0.0f, fmaf(-gamma, gradient, reflected));
        }
        if (output)
            output[k] = y;
        else
            z[k] = y - correction;  // z + y - x
    }
}

// Input pointers must stay valid until return. The single solve-owned allocation
// is shared by all iterations. The result is the last nonnegative proximal output.
template<bool drs>
int solve_transport(
        const float *cost, const float *rows, const float *cols, float *out,
        int m, int n, float gamma, float mu, int steps, void *stream_ptr) {
    if (!cost || !rows || !cols || !out || m <= 0 || n <= 0 || steps <= 0 ||
        !(gamma > 0.0f) || !(mu > 0.0f) || !std::isfinite(gamma) || !std::isfinite(mu))
        return cudaErrorInvalidValue;
    const size_t M = static_cast<size_t>(m);
    const size_t N = static_cast<size_t>(n);
    const size_t limit = (std::numeric_limits<size_t>::max)() / sizeof(float);
    if (M > limit / N) return cudaErrorInvalidValue;
    const size_t count = M * N;
    const size_t chunks = ceil_div(M, rows_per_chunk);
    const size_t partial_count = chunks * N;  // chunks <= M.
    size_t total = count;
    const size_t sizes[] = {M, N, partial_count, 1};
    for (size_t length : sizes) {
        if (length > limit - total) return cudaErrorInvalidValue;
        total += length;
    }

    auto stream = static_cast<cudaStream_t>(stream_ptr);
    float *z = nullptr;
    cudaError_t status = cudaMalloc(reinterpret_cast<void **>(&z), total * sizeof(float));
    if (status != cudaSuccess) return status;
    float *dr = z + count;
    float *dc = dr + M;
    float *partials = dc + N;
    float *grand = partials + partial_count;

    const size_t tiles = ceil_div(N, warp);
    const size_t tasks = M + chunks * tiles;
    const unsigned reduce_blocks = grid_size(tasks);
    const unsigned finish_blocks = grid_size(1 + ceil_div(N, threads));
    const unsigned update_blocks = grid_size(ceil_div(count, threads));
    const float drs_scale = 1.0f / (1.0f + gamma * mu);

    status = cudaMemsetAsync(z, 0, count * sizeof(float), stream);
    for (int k = 0; k < steps && status == cudaSuccess; ++k) {
        reduce_state<<<reduce_blocks, threads, 0, stream>>>(z, rows, dr, partials, M, N, tiles, tasks);
        status = cudaGetLastError();
        if (status != cudaSuccess) break;
        finish_corrections<<<finish_blocks, threads, 0, stream>>>(dr, partials, cols, dc, grand, M, N, chunks);
        status = cudaGetLastError();
        if (status != cudaSuccess) break;
        float *final_output = (k == steps - 1) ? out : nullptr;
        if (count <= static_cast<size_t>((std::numeric_limits<int>::max)())) {
            update_state<drs><<<update_blocks, threads, 0, stream>>>(
                z, cost, final_output, dr, dc, grand, static_cast<uint32_t>(count),
                static_cast<uint32_t>(n), gamma, mu, drs_scale);
        } else {
            update_state<drs><<<update_blocks, threads, 0, stream>>>(
                z, cost, final_output, dr, dc, grand, count, N, gamma, mu, drs_scale);
        }
        status = cudaGetLastError();
    }
    const cudaError_t completed = cudaStreamSynchronize(stream);
    const cudaError_t released = cudaFree(z);
    if (status != cudaSuccess) return status;
    return completed != cudaSuccess ? completed : released;
}

}  // namespace

#ifdef _WIN32
#define TRANSPORT_EXPORT __declspec(dllexport)
#else
#define TRANSPORT_EXPORT __attribute__((visibility("default")))
#endif

extern "C" TRANSPORT_EXPORT int dys_solve_cuda(
        const float *cost, const float *rows, const float *cols, float *out,
        int m, int n, float gamma, float mu, int steps, void *stream_ptr) {
    return solve_transport<false>(cost, rows, cols, out, m, n, gamma, mu, steps, stream_ptr);
}

extern "C" TRANSPORT_EXPORT int drs_solve_cuda(
        const float *cost, const float *rows, const float *cols, float *out,
        int m, int n, float gamma, float mu, int steps, void *stream_ptr) {
    return solve_transport<true>(cost, rows, cols, out, m, n, gamma, mu, steps, stream_ptr);
}
