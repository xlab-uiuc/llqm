#include "quantfx/core/qec_sim.hpp"
#include <random>
#include <queue>
#include <deque>
#include <vector>
#include <algorithm>
#include <cmath>

namespace quantfx {

struct Event {
  enum Type { ARRIVE_DECODER, DONE_DECODE } type;
  double t_us;
  uint64_t cycle_id;
  bool operator>(const Event& o) const { return t_us > o.t_us; }
};

static double clamp_nonneg(double x) { return x < 0.0 ? 0.0 : x; }

QecSimStats run_qec_latency_sim(const QecSimConfig& cfg) {
  std::mt19937_64 rng(cfg.seed ? cfg.seed : std::random_device{}());
  std::normal_distribution<double> net_j(0.0, cfg.net_jitter_us);
  std::normal_distribution<double> dec_j(0.0, cfg.decode_jitter_us);

  const double period_us = 1e6 / cfg.cycle_hz;

  std::deque<uint64_t> backlog;
  std::vector<double> reaction_us;
  reaction_us.reserve(cfg.cycles);

  double sum_backlog = 0.0;
  double max_backlog = 0.0;

  bool decoder_busy = false;
  std::vector<uint64_t> current_batch;

  auto schedule_decode = [&](double now_us,
                             std::priority_queue<Event, std::vector<Event>, std::greater<Event>>& pq) {
    if (decoder_busy) return;
    if (backlog.size() < cfg.batch_size) return;

    decoder_busy = true;
    current_batch.clear();
    for (uint32_t i = 0; i < cfg.batch_size; i++) {
      current_batch.push_back(backlog.front());
      backlog.pop_front();
    }
    double service = clamp_nonneg(cfg.decode_mean_us + dec_j(rng));
    pq.push(Event{Event::DONE_DECODE, now_us + service, current_batch.back()});
  };

  std::priority_queue<Event, std::vector<Event>, std::greater<Event>> pq;

  for (uint64_t i = 0; i < cfg.cycles; i++) {
    double t0 = i * period_us;
    double one_way = clamp_nonneg(cfg.net_latency_us + net_j(rng));
    pq.push(Event{Event::ARRIVE_DECODER, t0 + one_way, i});
  }

  auto cycle_start_us = [&](uint64_t cid){ return cid * period_us; };

  uint64_t decoded_cycles = 0;
  uint64_t missed = 0;

  while (!pq.empty()) {
    auto ev = pq.top(); pq.pop();
    double now = ev.t_us;

    sum_backlog += (double)backlog.size();
    if ((double)backlog.size() > max_backlog) max_backlog = (double)backlog.size();

    if (ev.type == Event::ARRIVE_DECODER) {
      backlog.push_back(ev.cycle_id);
      schedule_decode(now, pq);
      continue;
    }

    if (ev.type == Event::DONE_DECODE) {
      double back = clamp_nonneg(cfg.net_latency_us + net_j(rng));
      double done_time = now + back;

      for (auto cid : current_batch) {
        double rt = done_time - cycle_start_us(cid);
        reaction_us.push_back(rt);
        if (rt > period_us) missed++;
        decoded_cycles++;
      }

      decoder_busy = false;
      current_batch.clear();
      schedule_decode(now, pq);
    }
  }

  QecSimStats st;
  if (!reaction_us.empty()) {
    std::sort(reaction_us.begin(), reaction_us.end());
    double mean = 0.0;
    for (double x : reaction_us) mean += x;
    mean /= reaction_us.size();
    st.mean_reaction_us = mean;
    st.max_reaction_us = reaction_us.back();
    size_t p95_idx = (size_t)std::floor(0.95 * (reaction_us.size() - 1));
    st.p95_reaction_us = reaction_us[p95_idx];
  }
  st.miss_rate = decoded_cycles ? ((double)missed / (double)decoded_cycles) : 0.0;
  st.mean_backlog = cfg.cycles ? (sum_backlog / (double)cfg.cycles) : 0.0;
  st.max_backlog = max_backlog;
  return st;
}

} // namespace quantfx
