#include "quantfx/core/qasm2_parser.hpp"
#include <fstream>
#include <sstream>
#include <regex>
#include <stdexcept>
#include <cctype>
#include <cmath>

namespace quantfx {

static std::string trim(std::string s) {
  auto isws = [](unsigned char c){ return std::isspace(c); };
  while (!s.empty() && isws((unsigned char)s.front())) s.erase(s.begin());
  while (!s.empty() && isws((unsigned char)s.back())) s.pop_back();
  return s;
}

static void strip_comment(std::string& line) {
  auto pos = line.find("//");
  if (pos != std::string::npos) line = line.substr(0, pos);
}

static int parse_index(const std::string& tok0, const std::string& reg_name) {
  auto tok = trim(tok0);
  auto l = tok.find('[');
  auto r = tok.find(']');
  if (l == std::string::npos || r == std::string::npos || r <= l+1) throw std::runtime_error("bad index token: " + tok);
  auto name = trim(tok.substr(0, l));
  if (name != reg_name) throw std::runtime_error("unexpected register name: " + name);
  return std::stoi(trim(tok.substr(l+1, r-l-1)));
}

double Qasm2Parser::parse_angle_expr(const std::string& s0) {
  auto s = trim(s0);
  if (s.empty()) return 0.0;
  bool neg = false;
  if (s.front() == '+') { s.erase(s.begin()); s = trim(s); }
  if (!s.empty() && s.front() == '-') { neg = true; s.erase(s.begin()); s = trim(s); }

  double base = 0.0;
  auto slash = s.find('/');
  std::string a = (slash == std::string::npos) ? s : s.substr(0, slash);
  std::string b = (slash == std::string::npos) ? "" : s.substr(slash+1);

  a = trim(a); b = trim(b);
  if (a == "pi") base = M_PI;
  else base = std::stod(a);

  if (!b.empty()) base /= std::stod(b);
  return neg ? -base : base;
}

Circuit Qasm2Parser::parse_file(const std::string& path) const {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("failed to open: " + path);
  std::ostringstream oss; oss << ifs.rdbuf();
  return parse_string(oss.str());
}

Circuit Qasm2Parser::parse_string(const std::string& text) const {
  Circuit c;

  std::regex qreg_re(R"(^\s*qreg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*;\s*$)");
  std::regex creg_re(R"(^\s*creg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*;\s*$)");
  std::regex h_re(R"(^\s*h\s+([A-Za-z_]\w*\s*\[\s*\d+\s*\])\s*;\s*$)");
  std::regex x_re(R"(^\s*x\s+([A-Za-z_]\w*\s*\[\s*\d+\s*\])\s*;\s*$)");
  std::regex rx_re(R"(^\s*rx\s*\(\s*([^\)]+)\s*\)\s+([A-Za-z_]\w*\s*\[\s*\d+\s*\])\s*;\s*$)");
  std::regex rz_re(R"(^\s*rz\s*\(\s*([^\)]+)\s*\)\s+([A-Za-z_]\w*\s*\[\s*\d+\s*\])\s*;\s*$)");
  std::regex cx_re(R"(^\s*cx\s+([A-Za-z_]\w*\s*\[\s*\d+\s*\])\s*,\s*([A-Za-z_]\w*\s*\[\s*\d+\s*\])\s*;\s*$)");
  std::regex meas_re(R"(^\s*measure\s+([A-Za-z_]\w*\s*\[\s*\d+\s*\])\s*->\s*([A-Za-z_]\w*\s*\[\s*\d+\s*\])\s*;\s*$)");
  std::regex barrier_re(R"(^\s*barrier\b.*;\s*$)");
  std::regex ignore_re(R"(^\s*(OPENQASM|include)\b.*;\s*$)");

  std::string qreg_name = "q";
  std::string creg_name = "c";
  bool have_qreg = false;
  bool have_creg = false;

  std::istringstream iss(text);
  std::string line;
  while (std::getline(iss, line)) {
    strip_comment(line);
    line = trim(line);
    if (line.empty()) continue;

    std::smatch m;
    if (std::regex_match(line, m, ignore_re)) continue;

    if (std::regex_match(line, m, qreg_re)) {
      qreg_name = m[1].str();
      c.num_qubits = std::stoi(m[2].str());
      have_qreg = true;
      continue;
    }
    if (std::regex_match(line, m, creg_re)) {
      creg_name = m[1].str();
      c.num_clbits = std::stoi(m[2].str());
      have_creg = true;
      continue;
    }
    if (!have_qreg) throw std::runtime_error("qreg must appear before gates");

    if (std::regex_match(line, m, barrier_re)) {
      c.insts.push_back(Inst{OpType::BARRIER, -1, -1, 0.0, -1, line});
      continue;
    }
    if (std::regex_match(line, m, h_re)) {
      int q = parse_index(m[1].str(), qreg_name);
      c.insts.push_back(Inst{OpType::H, q, -1, 0.0, -1, line});
      continue;
    }
    if (std::regex_match(line, m, x_re)) {
      int q = parse_index(m[1].str(), qreg_name);
      c.insts.push_back(Inst{OpType::X, q, -1, 0.0, -1, line});
      continue;
    }
    if (std::regex_match(line, m, rx_re)) {
      double th = parse_angle_expr(m[1].str());
      int q = parse_index(m[2].str(), qreg_name);
      c.insts.push_back(Inst{OpType::RX, q, -1, th, -1, line});
      continue;
    }
    if (std::regex_match(line, m, rz_re)) {
      double th = parse_angle_expr(m[1].str());
      int q = parse_index(m[2].str(), qreg_name);
      c.insts.push_back(Inst{OpType::RZ, q, -1, th, -1, line});
      continue;
    }
    if (std::regex_match(line, m, cx_re)) {
      int qc = parse_index(m[1].str(), qreg_name);
      int qt = parse_index(m[2].str(), qreg_name);
      c.insts.push_back(Inst{OpType::CX, qc, qt, 0.0, -1, line});
      continue;
    }
    if (std::regex_match(line, m, meas_re)) {
      if (!have_creg) throw std::runtime_error("creg must be declared before measure");
      int q = parse_index(m[1].str(), qreg_name);
      int cb = parse_index(m[2].str(), creg_name);
      c.insts.push_back(Inst{OpType::MEASURE, q, -1, 0.0, cb, line});
      continue;
    }

    throw std::runtime_error("unrecognized line: " + line);
  }

  return c;
}

} // namespace quantfx
