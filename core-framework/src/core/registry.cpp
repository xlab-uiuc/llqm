#include "quantfx/core/registry.hpp"
#include <algorithm>
#include <stdexcept>

#if defined(__unix__) && !defined(__APPLE__)
  #include <dlfcn.h>
#endif

namespace quantfx {

void BackendRegistry::register_backend(const std::string& name, Factory factory) {
  factories_[name] = std::move(factory);
}

std::vector<std::string> BackendRegistry::list_backends() const {
  std::vector<std::string> names;
  names.reserve(factories_.size());
  for (const auto& kv : factories_) names.push_back(kv.first);
  std::sort(names.begin(), names.end());
  return names;
}

std::unique_ptr<IBackend> BackendRegistry::create(const std::string& name) const {
  auto it = factories_.find(name);
  if (it == factories_.end()) return nullptr;
  return (it->second)();
}

void BackendRegistry::load_plugin(const std::string& path) {
#if defined(__unix__) && !defined(__APPLE__)
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) throw std::runtime_error(std::string("dlopen failed: ") + dlerror());

  using RegFn = void(*)(BackendRegistry*);
  dlerror();
  void* sym = dlsym(handle, "qfx_register_plugin");
  const char* err = dlerror();
  if (err || !sym) throw std::runtime_error("dlsym(qfx_register_plugin) failed");
  auto fn = reinterpret_cast<RegFn>(sym);
  fn(this);
#else
  (void)path;
  throw std::runtime_error("Plugin loading not supported on this platform in this demo");
#endif
}

BackendRegistry& global_registry() {
  static BackendRegistry reg;
  return reg;
}

} // namespace quantfx
