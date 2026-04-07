#pragma once
#include "quantfx/core/ir.hpp"
#include <string>

namespace quantfx {

class Qasm2Parser {
public:
  Circuit parse_file(const std::string& path) const;
  Circuit parse_string(const std::string& text) const;

private:
  static double parse_angle_expr(const std::string& s);
};

} // namespace quantfx
