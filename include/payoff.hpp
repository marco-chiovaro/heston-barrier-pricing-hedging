#ifndef PAYOFF_HPP
#define PAYOFF_HPP

#include <algorithm>

class Payoff {
public:
    virtual double operator()(double spot) const = 0;
    virtual ~Payoff() = default;
};

class CallPayoff : public Payoff {
private:
    double strike;
public:
    explicit CallPayoff(double K) : strike(K) {}
    double operator()(double spot) const override {
        return std::max(spot - strike, 0.0);
    }
};

class PutPayoff : public Payoff {
private:
    double strike;
public:
    explicit PutPayoff(double K) : strike(K) {}
    double operator()(double spot) const override {
        return std::max(strike - spot, 0.0);
    }
};

#endif
