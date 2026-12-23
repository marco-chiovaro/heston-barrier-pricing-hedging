#ifndef PROCESS_HPP
#define PROCESS_HPP

#include <cmath>
#include <algorithm>

struct State {
    double spot;
    double variance;
};

class StochasticProcess {
public:
    virtual State initial_state(double initial_spot) const = 0;
    virtual State evolve_state(State current, double dt, double z1, double z2) const = 0;
    virtual double get_drift() const = 0;
    virtual double get_volatility() const = 0;
    virtual StochasticProcess* clone_with_vol_shift(double h_V) const = 0;
    virtual ~StochasticProcess() = default;
};

class GeometricBrownianMotion : public StochasticProcess {
private:
    double drift;
    double volatility;

public:
    GeometricBrownianMotion(double r, double vol);

    State initial_state(double initial_spot) const override {
        return {initial_spot, volatility * volatility};
    }

    State evolve_state(State current, double dt, double z1, double /*z2*/) const override {
        double exponent = (drift - 0.5 * volatility * volatility) * dt
                          + (volatility * std::sqrt(dt) * z1);
        return {current.spot * std::exp(exponent), current.variance};
    }

    [[nodiscard]] double get_drift() const override { return drift; }
    [[nodiscard]] double get_volatility() const override { return volatility; }

    StochasticProcess* clone_with_vol_shift(double h_V) const override {
        return new GeometricBrownianMotion(drift, std::max(1e-5, volatility + h_V));
    }
};

class HestonProcess : public StochasticProcess {
private:
    double drift;   // Tasso risk-free r
    double v0;      // Varianza iniziale (sigma_0^2)
    double kappa;   // Velocità di mean-reversion della varianza
    double theta;   // Varianza media di lungo periodo
    double xi;      // Vol-of-vol (volatilità della varianza)
    double rho;     // Correlazione tra prezzo e varianza (tipicamente < 0)

public:
    HestonProcess(double r, double v0_, double kappa_, double theta_, double xi_, double rho_)
        : drift(r), v0(v0_), kappa(kappa_), theta(theta_), xi(xi_), rho(rho_) {}

    State initial_state(double initial_spot) const override {
        return {initial_spot, v0};
    }

    // Schema Full Truncation Euler (Lord, Koekkoek, Van Dijk)
    State evolve_state(State current, double dt, double z1, double z2) const override {
        double v_pos = std::max(current.variance, 0.0);
        double sqrt_v = std::sqrt(v_pos);
        double sqrt_dt = std::sqrt(dt);

        // Costruisce shock correlato z_v = rho * z1 + sqrt(1 - rho^2) * z2
        double z_s = z1;
        double z_v = rho * z1 + std::sqrt(1.0 - rho * rho) * z2;

        double next_spot = current.spot * std::exp(
            (drift - 0.5 * v_pos) * dt + sqrt_v * sqrt_dt * z_s
        );
        double next_var = current.variance + kappa * (theta - v_pos) * dt
                          + xi * sqrt_v * sqrt_dt * z_v;

        return {next_spot, next_var};
    }

    [[nodiscard]] double get_drift() const override { return drift; }
    [[nodiscard]] double get_volatility() const override { return std::sqrt(v0); }

    // Shift parallelo su sqrt(v0) e sqrt(theta) per il calcolo del Vega in sala operativa
    StochasticProcess* clone_with_vol_shift(double h_V) const override {
        double sig0_new = std::max(1e-5, std::sqrt(v0) + h_V);
        double sig_th_new = std::max(1e-5, std::sqrt(theta) + h_V);
        return new HestonProcess(drift, sig0_new * sig0_new, kappa, sig_th_new * sig_th_new, xi, rho);
    }
};

#endif
