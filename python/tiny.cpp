#include <atomic>             
#include <cstddef>            
#include <cuda_runtime_api.h> // error on laptop, but runs through kaggle.py
#include <stdexcept>          

static std::atomic<long> allocs{0}, frees{0}, records{0}; 

#builds libtiny.so

extern "C" {                                              
    void* tiny_alloc(size_t size, int, cudaStream_t) {    
        if (size == 0) return nullptr;                    
        void* p = nullptr;                                
        
        if(cudaMalloc(&p, size) != cudaSuccess) throw std::runtime_error("tiny_alloc out of memory");
        allocs++;                                         
        return p;                                         
    }                                                     
                                                      
void tiny_free(void* p, size_t, int, cudaStream_t) {      
    if (!p) return;                                       
    cudaFree(p);                                          
    frees++;                                              
}
void tiny_record_stream(void*, cudaStream_t) {records++;} // record-stream hook: only counts the call; the pointer and stream are unused
long tiny_count(int which) {return which == 0 ? allocs : which == 1 ? frees: records; } // 0 = allocs, 1 = frees, anything else = records
}