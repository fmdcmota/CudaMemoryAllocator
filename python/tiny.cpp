#include <atomic>             // std::atomic, for thread-safe counters
#include <cstddef>            // size_t and other std typedefs
#include <cuda_runtime_api.h> // CUDA runtime API: cudaMalloc, cudaStream_t, cudaSuccess
#include <stdexcept>          // standard exception types, for throwing errors

static std::atomic<long> allocs{0}, frees{0}, records{0}; // file-private counters (allocations, frees, records), all start at 0

extern "C" {                                              // C linkage: symbol names are not C++-mangled, so C / ctypes / Python can find them
    void* tiny_alloc(size_t size, int, cudaStream_t) {    // allocate `size` bytes on the GPU; 2nd arg (int) and 3rd arg (CUDA stream) are unused; returns a device pointer
        if (size == 0) return nullptr;                    // zero-byte request: return null and do nothing
        void* p = nullptr;                                // will receive the device pointer from cudaMalloc
        // cudaMalloc writes the new device address into p (hence &p). If it fails, p stays nullptr and we throw.
        // NOTE: a C++ exception thrown here crosses the C boundary into ctypes, which cannot catch it (undefined behavior).
        if(cudaMalloc(&p, size) != cudaSuccess) throw std::runtime_error("tiny_alloc out of memory");
        allocs++;                                         // count this successful allocation
        return p;                                         // hand the device pointer back to the caller
    }                                                     // end of tiny_alloc
}                                                         // end of extern "C" block
// NOTE: the functions below are outside the extern "C" block, so their names are C++-mangled and ctypes cannot find them by name.
void tiny_free(void* p, size_t, int, cudaStream_t) {      // free a device pointer; size, int and stream args are unused
    if (!p) return;                                       // freeing nullptr is a no-op
    cudaFree(p);                                          // return value is ignored, so a failed free still counts below
    frees++;                                              // count this free
}
void tiny_record_stream(void*, cudaStream_t) {records++;} // record-stream hook: only counts the call; the pointer and stream are unused
long tiny_count(int which) {return which == 0 ? allocs : which == 1 ? frees: records; } // 0 = allocs, 1 = frees, anything else = records
