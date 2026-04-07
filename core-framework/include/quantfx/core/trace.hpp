#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace quantfx {

struct TraceEvent {
  std::string name;
  std::string cat{"quantfx"};
  char ph{'X'};
  uint64_t ts_us{0};
  uint64_t dur_us{0};
  int pid{1};
  int tid{1};
};

class TraceRecorder {
public:
  void begin(const std::string& name, const std::string& cat = "quantfx");
  void end();
  void write_json(const std::string& path) const;

private:
  struct StackFrame { std::string name; std::string cat; uint64_t ts_us; int tid; };
  std::vector<TraceEvent> events_;
  std::vector<StackFrame> stack_;
};

class ScopedTrace {
public:
  ScopedTrace(TraceRecorder* tr, const std::string& name, const std::string& cat = "quantfx")
    : tr_(tr) { if (tr_) tr_->begin(name, cat); }
  ~ScopedTrace() { if (tr_) tr_->end(); }
private:
  TraceRecorder* tr_{nullptr};
};

} // namespace quantfx
