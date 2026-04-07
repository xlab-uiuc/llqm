#pragma once
#include "quantfx/core/ir.hpp"
#include <memory>
#include <string>
#include <vector>

namespace quantfx {

struct PassContext {};

class IPass {
public:
  virtual ~IPass() = default;
  virtual std::string name() const = 0;
  virtual void run(Circuit& c, PassContext& ctx) = 0;
};

class PassManager {
public:
  void add(std::unique_ptr<IPass> pass);
  void run(Circuit& c, PassContext& ctx);
private:
  std::vector<std::unique_ptr<IPass>> passes_;
};

class RemoveBarriersPass final : public IPass {
public:
  std::string name() const override { return "RemoveBarriers"; }
  void run(Circuit& c, PassContext& ctx) override;
};

} // namespace quantfx
