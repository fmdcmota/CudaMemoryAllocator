import ctypes, os, torch

def load(path, prefix="tessera"):
    path = os.path.abspath(path)
    lib = ctypes.CDLL(path)
    address = lambda name: ctypes.cast(getattr(lib, f"{prefix}_{name}"), ctypes.c_void_p).value
    a = torch.cuda.memory.CUDAPluggableAllocator(path, f"{prefix}_alloc", f"{prefix}_free")
    a.allocator().set_record_stream_fn(address("record_stream"))
    if hasattr(lib, f"{prefix}_empty_cache"):
        a.allocator().set_reset_fn(address("empty_cache"))
    torch.cuda.memory.change_current_allocator(a)
    return lib