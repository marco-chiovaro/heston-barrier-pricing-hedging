#ifndef OPTION_HPP
#define OPTION_HPP

#include "payoff.hpp"
#include <vector>
#include <algorithm>

class Option {
protected:
    const Payoff& payoff;

public:
    explicit Option(const Payoff& p) : payoff(p) {}
    virtual double get_payoff(const std::vector<double>& path) const = 0;
    virtual ~Option() = default;
};

class EuropeanOption : public Option {
public:
    explicit EuropeanOption(const Payoff& p) : Option(p) {}
    double get_payoff(const std::vector<double>& path) const override {
        return payoff(path.back());
    }
};

class AsianOption : public Option {
public:
    explicit AsianOption(const Payoff& p) : Option(p) {}
    double get_payoff(const std::vector<double>& path) const override {
        double sum = 0.0;
        for (double price : path) {
            sum += price;
        }
        double average = sum / static_cast<double>(path.size());
        return payoff(average);
    }
};

class DownAndInPutOption : public Option {
private:
    double barrier;

public:
    DownAndInPutOption(const Payoff& p, double B) : Option(p), barrier(B) {}

    double get_payoff(const std::vector<double>& path) const override {
        double min_spot = *std::min_element(path.begin(), path.end());
        if (min_spot <= barrier) {
            return payoff(path.back());
        }
        return 0.0;
    }

    [[nodiscard]] inline double get_barrier() const { return barrier; }
};

#endif
