#include "quantfx/core/passes.hpp"

namespace quantfx {

void PassManager::add(std::unique_ptr<IPass> pass) {
  passes_.push_back(std::move(pass));
}

void PassManager::run(Circuit& c, PassContext& ctx) {
  for (auto& p : passes_) p->run(c, ctx);
}

void RemoveBarriersPass::run(Circuit& c, PassContext&) {
  std::vector<Inst> out;
  out.reserve(c.insts.size());
  for (const auto& inst : c.insts) {
    if (inst.op == OpType::BARRIER) continue;
    out.push_back(inst);
  }
  c.insts.swap(out);
}

} // namespace quantfx
