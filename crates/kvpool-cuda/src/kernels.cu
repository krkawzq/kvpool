// Descriptor-driven device copies for the transfer engine.
//
// Every scatter (staging -> paged KV) and gather (paged KV -> staging) is a
// list of byte runs `{src, dst, len}` built on the host. The list lives in
// pinned host memory mapped into the device address space, so a chunk needs
// no separate descriptor upload. The grid is small (a few CTAs per SM, so
// concurrent model kernels keep most SMs); each CTA walks its descriptors
// with the next one's PCIe read in flight while it copies the current run,
// using the widest access the run's alignment allows.

#include <stdint.h>

struct Desc {
    uint64_t src;
    uint64_t dst;
    uint32_t len;
    uint32_t pad;
};

template <typename T>
__device__ __forceinline__ uint32_t copy_body(const char* __restrict__ s, char* __restrict__ d, uint32_t len) {
    const T* ss = reinterpret_cast<const T*>(s);
    T* dd = reinterpret_cast<T*>(d);
    uint32_t n = len / sizeof(T);
    uint32_t i = threadIdx.x;
    // Two independent accesses in flight per thread.
    for (; i + blockDim.x < n; i += 2 * blockDim.x) {
        T a = ss[i];
        T b = ss[i + blockDim.x];
        dd[i] = a;
        dd[i + blockDim.x] = b;
    }
    for (; i < n; i += blockDim.x) {
        dd[i] = ss[i];
    }
    return n * sizeof(T);
}

extern "C" __global__ void kvpool_copy(const Desc* __restrict__ descs, uint32_t n, uint64_t src_base, uint64_t dst_base) {
    __shared__ Desc d;
    Desc next;
    uint32_t i = blockIdx.x;
    if (threadIdx.x == 0 && i < n) {
        next = descs[i];
    }
    for (; i < n; i += gridDim.x) {
        if (threadIdx.x == 0) {
            d = next;
            if (i + gridDim.x < n) {
                next = descs[i + gridDim.x];
            }
        }
        __syncthreads();
        const char* s = reinterpret_cast<const char*>(src_base + d.src);
        char* t = reinterpret_cast<char*>(dst_base + d.dst);
        uint32_t len = d.len;
        uint64_t a = reinterpret_cast<uint64_t>(s) | reinterpret_cast<uint64_t>(t);
        uint32_t done;
        if ((a & 15) == 0) {
            done = copy_body<uint4>(s, t, len);
        } else if ((a & 7) == 0) {
            done = copy_body<uint2>(s, t, len);
        } else if ((a & 3) == 0) {
            done = copy_body<uint32_t>(s, t, len);
        } else {
            done = 0;
        }
        for (uint32_t j = done + threadIdx.x; j < len; j += blockDim.x) {
            t[j] = s[j];
        }
        __syncthreads();
    }
}

// Test and bench helper: keeps the SMs busy for `iters` dependent FMA rounds
// per thread, standing in for model compute.
extern "C" __global__ void kvpool_spin(float* out, uint32_t iters) {
    float x = threadIdx.x * 1e-3f, y = 1.0001f;
    for (uint32_t i = 0; i < iters; ++i) {
        x = fmaf(x, y, 1e-7f);
        y = fmaf(y, 0.99999f, 1e-8f);
    }
    if (x == 12345.0f) {
        out[blockIdx.x] = x + y;
    }
}
