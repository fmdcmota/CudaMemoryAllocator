#pragma once
#include <cstddef>
#include <cstdint>
namespace tessera {
using StreamId = uintptr_t;
using EventId = uint64_t;
struct Device {
  virtual void* raw_alloc(size_t bytes) = 0;      // nullptr when full
  virtual void raw_free(void* p) = 0;
  virtual EventId record_event(StreamId s) = 0;
  virtual bool event_done(EventId e) = 0;
  virtual void wait_event(EventId e) = 0;
  virtual void release_event(EventId e) = 0;
  virtual ~Device() = default;
};
}
