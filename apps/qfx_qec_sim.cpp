#include "quantfx/core/qec_sim.hpp"
#include <iostream>
#include <string>

using namespace quantfx;

static void usage() {
  std::cout <<
R"(qfx-qec-sim options:
  --cycles <N>             (default: 100000)
  --cycle-hz <Hz>          (default: 1e6)
  --net-latency-us <us>    (default: 2)
  --net-jitter-us <us>     (default: 0.2)
  --decode-mean-us <us>    (default: 10)
  --decode-jitter-us <us>  (default: 1)
  --batch-size <N>         (default: 1)
  --seed <N>               (default: 0 -> random)
)";
}

static std::string get_arg(int argc, char** argv, const std::string& k, const std::string& def="") {
  for (int i=1;i<argc-1;i++) if (std::string(argv[i])==k) return argv[i+1];
  return def;
}

int main(int argc, char** argv) {
  if (argc == 1 || get_arg(argc, argv, "--help", "") != "") {
    usage();
    return 0;
  }

  QecSimConfig cfg;
  cfg.cycles = (uint64_t)std::stoull(get_arg(argc, argv, "--cycles", "100000"));
  cfg.cycle_hz = std::stod(get_arg(argc, argv, "--cycle-hz", "1e6"));
  cfg.net_latency_us = std::stod(get_arg(argc, argv, "--net-latency-us", "2"));
  cfg.net_jitter_us = std::stod(get_arg(argc, argv, "--net-jitter-us", "0.2"));
  cfg.decode_mean_us = std::stod(get_arg(argc, argv, "--decode-mean-us", "10"));
  cfg.decode_jitter_us = std::stod(get_arg(argc, argv, "--decode-jitter-us", "1"));
  cfg.batch_size = (uint32_t)std::stoul(get_arg(argc, argv, "--batch-size", "1"));
  cfg.seed = (uint64_t)std::stoull(get_arg(argc, argv, "--seed", "0"));

  auto st = run_qec_latency_sim(cfg);

  std::cout << "QEC latency sim stats\n";
  std::cout << "  mean reaction (us): " << st.mean_reaction_us << "\n";
  std::cout << "  p95  reaction (us): " << st.p95_reaction_us << "\n";
  std::cout << "  max  reaction (us): " << st.max_reaction_us << "\n";
  std::cout << "  miss rate:          " << st.miss_rate << "\n";
  std::cout << "  mean backlog:       " << st.mean_backlog << "\n";
  std::cout << "  max  backlog:       " << st.max_backlog << "\n";
  return 0;
}
