#include "quantfx/core/qasm2_parser.hpp"
#include "quantfx/core/passes.hpp"
#include "quantfx/core/registry.hpp"
#include "quantfx/core/builtin_backends.hpp"
#include "quantfx/core/trace.hpp"
#include <iostream>
#include <stdexcept>

using namespace quantfx;

static void usage() {
  std::cout <<
R"(qfx-cli options:
  --list-backends
  --plugin <path_to_so>          (optional, can repeat)
  --backend <name>               (default: statevector)
  --in <file.qasm>
  --shots <N>                    (default: 1024)
  --seed <N>                     (default: 0 -> random)
  --trace <trace.json>           (optional)
)";
}

static bool has_arg(int argc, char** argv, const std::string& k) {
  for (int i=1;i<argc;i++) if (argv[i]==k) return true;
  return false;
}

static std::string get_arg(int argc, char** argv, const std::string& k, const std::string& def="") {
  for (int i=1;i<argc-1;i++) if (argv[i]==k) return argv[i+1];
  return def;
}

int main(int argc, char** argv) {
  try {
    register_builtin_backends();

    if (argc == 1 || has_arg(argc, argv, "--help") || has_arg(argc, argv, "-h")) {
      usage();
      return 0;
    }

    for (int i=1; i<argc-1; i++) {
      if (std::string(argv[i]) == "--plugin") global_registry().load_plugin(argv[i+1]);
    }

    if (has_arg(argc, argv, "--list-backends")) {
      for (auto& n : global_registry().list_backends()) std::cout << n << "\n";
      return 0;
    }

    std::string in = get_arg(argc, argv, "--in");
    if (in.empty()) throw std::runtime_error("missing --in <file.qasm>");

    std::string backend_name = get_arg(argc, argv, "--backend", "statevector");
    uint64_t shots = (uint64_t)std::stoull(get_arg(argc, argv, "--shots", "1024"));
    uint64_t seed  = (uint64_t)std::stoull(get_arg(argc, argv, "--seed", "0"));
    std::string trace_path = get_arg(argc, argv, "--trace", "");

    TraceRecorder tr;
    {
      ScopedTrace total(&tr, "total");

      Qasm2Parser parser;
      Circuit c;
      {
        ScopedTrace t(&tr, "parse");
        c = parser.parse_file(in);
      }

      PassContext pctx;
      PassManager pm;
      pm.add(std::make_unique<RemoveBarriersPass>());
      {
        ScopedTrace t(&tr, "passes");
        pm.run(c, pctx);
      }

      auto backend = global_registry().create(backend_name);
      if (!backend) throw std::runtime_error("unknown backend: " + backend_name);

      RunOptions opts;
      opts.shots = shots;
      opts.seed = seed;

      Result res;
      {
        ScopedTrace t(&tr, "backend.run", backend_name);
        res = backend->run(c, opts);
      }

      std::cout << "Backend: " << backend->name() << "\n";
      std::cout << "Shots: " << shots << "\n";
      std::cout << "Counts:\n";
      for (const auto& kv : res.counts) {
        std::cout << "  " << kv.first << " : " << kv.second << "\n";
      }
    }

    if (!trace_path.empty()) {
      tr.write_json(trace_path);
      std::cout << "Wrote trace: " << trace_path << "\n";
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    usage();
    return 1;
  }
}
