#pragma once
#include "quantfx/core/backend.hpp"
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace quantfx {

class BackendRegistry {
public:
  using Factory = std::function<std::unique_ptr<IBackend>()>;

  void register_backend(const std::string& name, Factory factory);
  std::vector<std::string> list_backends() const;
  std::unique_ptr<IBackend> create(const std::string& name) const;

  // Plugin shared lib must export:
  //   extern "C" void qfx_register_plugin(quantfx::BackendRegistry*);
  void load_plugin(const std::string& path);

private:
  std::unordered_map<std::string, Factory> factories_;
};

BackendRegistry& global_registry();

} // namespace quantfx
