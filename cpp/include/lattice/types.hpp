#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace lattice {

enum class OptionStyle : std::uint8_t {
    European = 0,
    American = 1,
};

enum class OptionType : std::uint8_t {
    Call = 0,
    Put = 1,
};

enum class TreeMethod : std::uint8_t {
    CRR = 0,
    LeisenReimer = 1,
};

// Concise spec aliases
using Style = OptionStyle;
using Type = OptionType;
using Method = TreeMethod;

struct Dividend {
    double t{0.0};      // Ex-dividend time in years from valuation (0 < t <= T)
    double amount{0.0}; // Cash dividend amount per share in underlying currency
};

struct OptionSpec {
    double strike{100.0};
    double maturity{1.0}; // Time to expiry T in years
    OptionType type{OptionType::Call};
    OptionStyle style{OptionStyle::American};
};

struct Market {
    double spot{100.0};
    double rate{0.0};       // Continuously compounded risk-free rate r
    double yield{0.0};      // Continuous dividend/carry yield q (negative for contango ETFs like UNG)
    double volatility{0.2}; // Annualised volatility sigma
};

struct TreeConfig {
    int steps{200};
    TreeMethod method{TreeMethod::CRR};
};

inline double payoff_sign(OptionType type) noexcept {
    return type == OptionType::Call ? 1.0 : -1.0;
}

inline double intrinsic_value(double spot, double strike, OptionType type) noexcept {
    const double raw = (type == OptionType::Call) ? (spot - strike) : (strike - spot);
    return raw > 0.0 ? raw : 0.0;
}

} // namespace lattice
