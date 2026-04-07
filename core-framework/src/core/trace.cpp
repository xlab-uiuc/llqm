#include "quantfx/core/trace.hpp"
#include <chrono>
#include <fstream>
#include <sstream>

namespace quantfx {

static uint64_t now_us() {
  using namespace std::chrono;
  return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

void TraceRecorder::begin(const std::string& name, const std::string& cat) {
  stack_.push_back(StackFrame{name, cat, now_us(), 1});
}

void TraceRecorder::end() {
  if (stack_.empty()) return;
  auto frame = stack_.back();
  stack_.pop_back();
  uint64_t end_ts = now_us();
  TraceEvent ev;
  ev.name = frame.name;
  ev.cat = frame.cat;
  ev.ts_us = frame.ts_us;
  ev.dur_us = (end_ts >= frame.ts_us) ? (end_ts - frame.ts_us) : 0;
  ev.tid = frame.tid;
  events_.push_back(std::move(ev));
}

static std::string esc(const std::string& s) {
  std::ostringstream o;
  for (auto c : s) {
    switch (c) {
      case '"': o << "\\\""; break;
      case '\\': o << "\\\\"; break;
      case '\n': o << "\\n"; break;
      case '\r': o << "\\r"; break;
      case '\t': o << "\\t"; break;
      default: o << c;
    }
  }
  return o.str();
}

void TraceRecorder::write_json(const std::string& path) const {
  std::ofstream ofs(path);
  ofs << "{\n  \"traceEvents\": [\n";
  for (size_t i = 0; i < events_.size(); i++) {
    const auto& e = events_[i];
    ofs << "    {"
        << "\"name\":\"" << esc(e.name) << "\","
        << "\"cat\":\"" << esc(e.cat) << "\","
        << "\"ph\":\"" << e.ph << "\","
        << "\"ts\":" << e.ts_us << ","
        << "\"dur\":" << e.dur_us << ","
        << "\"pid\":" << e.pid << ","
        << "\"tid\":" << e.tid
        << "}";
    if (i + 1 != events_.size()) ofs << ",";
    ofs << "\n";
  }
  ofs << "  ]\n}\n";
}

} // namespace quantfx
