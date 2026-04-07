#pragma once
#include <cstdint>

namespace quantfx {

struct QecSimConfig {
  uint64_t cycles{100000};
  double cycle_hz{1e6};
  double net_latency_us{2.0};
  double net_jitter_us{0.2};
  double decode_mean_us{10.0};
  double decode_jitter_us{1.0};
  uint32_t batch_size{1};
  uint64_t seed{0};
};

struct QecSimStats {
  double mean_reaction_us{0};
  double p95_reaction_us{0};
  double max_reaction_us{0};
  double miss_rate{0};
  double mean_backlog{0};
  double max_backlog{0};
};

QecSimStats run_qec_latency_sim(const QecSimConfig& cfg);

} // namespace quantfx
