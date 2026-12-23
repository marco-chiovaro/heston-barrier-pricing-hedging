#include "../include/montecarlo.hpp"
#include "../include/process.hpp"
#include "../include/payoff.hpp"
#include "../include/xoshiro.hpp"
#include <cmath>
#include <vector>
#include <random>
#include <atomic>
#include <memory>
#include <omp.h>
#include <cstdint>
#include <algorithm>

GeometricBrownianMotion::GeometricBrownianMotion(double r, double vol)
    : drift(r), volatility(vol) {}

MonteCarloPricer::MonteCarloPricer(long sims, int steps, double T)
    : maturity(T), num_simulations(sims), num_steps(steps) {}

double MonteCarloPricer::price(double initial_spot, double discount_rate,
                               const StochasticProcess& process,
                               const Option& option) const {
    double dt = maturity / num_steps;
    double sum_payoffs = 0.0;
    long iterations = num_simulations / 2;

    static uint64_t master_seed = []() {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) | rd();
    }();
    static std::atomic<uint64_t> call_offset{0};

    int max_threads = omp_get_max_threads();
    uint64_t current_offset = call_offset.fetch_add(max_threads);

    #pragma omp parallel reduction(+:sum_payoffs)
    {
        int thread_id = omp_get_thread_num();
        Xoshiro256StarStar rng(master_seed + current_offset + thread_id);
        std::normal_distribution<double> norm(0.0, 1.0);

        std::vector<double> path1(num_steps + 1);
        std::vector<double> path2(num_steps + 1);

        #pragma omp for
        for (long i = 0; i < iterations; ++i) {
            State st1 = process.initial_state(initial_spot);
            State st2 = st1;
            path1[0] = st1.spot;
            path2[0] = st2.spot;

            for (int j = 1; j <= num_steps; ++j) {
                double z1 = norm(rng);
                double z2 = norm(rng);
                st1 = process.evolve_state(st1, dt, z1, z2);
                st2 = process.evolve_state(st2, dt, -z1, -z2);
                path1[j] = st1.spot;
                path2[j] = st2.spot;
            }
            sum_payoffs += (option.get_payoff(path1) + option.get_payoff(path2)) / 2.0;
        }
    }
    return (sum_payoffs / iterations) * std::exp(-discount_rate * maturity);
}

double MonteCarloPricer::price_with_seed(double spot, double rate,
                                         const StochasticProcess& process,
                                         const Option& option,
                                         uint64_t base_seed) const {
    double dt = maturity / num_steps;
    double sum_payoffs = 0.0;
    long iterations = num_simulations / 2;

    #pragma omp parallel reduction(+:sum_payoffs)
    {
        int thread_id = omp_get_thread_num();
        Xoshiro256StarStar rng(base_seed + thread_id);
        std::normal_distribution<double> norm(0.0, 1.0);

        std::vector<double> path1(num_steps + 1);
        std::vector<double> path2(num_steps + 1);

        #pragma omp for schedule(static)
        for (long i = 0; i < iterations; ++i) {
            State st1 = process.initial_state(spot);
            State st2 = st1;
            path1[0] = st1.spot;
            path2[0] = st2.spot;

            for (int j = 1; j <= num_steps; ++j) {
                double z1 = norm(rng);
                double z2 = norm(rng);
                st1 = process.evolve_state(st1, dt, z1, z2);
                st2 = process.evolve_state(st2, dt, -z1, -z2);
                path1[j] = st1.spot;
                path2[j] = st2.spot;
            }
            sum_payoffs += (option.get_payoff(path1) + option.get_payoff(path2)) / 2.0;
        }
    }
    return (sum_payoffs / iterations) * std::exp(-rate * maturity);
}

std::vector<double> MonteCarloPricer::price_batch(const std::vector<double>& spots,
                                                  const std::vector<double>& maturities,
                                                  double r, const StochasticProcess& process,
                                                  const Option& option) const {
    size_t n = spots.size();
    std::vector<double> results(n);
    for (size_t i = 0; i < n; ++i) {
        results[i] = price_with_seed(spots[i], r, process, option, 12345ULL);
    }
    return results;
}

RiskMetrics MonteCarloPricer::calculate_all_risks(double initial_spot, double r,
                                                  const StochasticProcess& process,
                                                  const Option& option) const {
    double dt = maturity / num_steps;
    double h_S = initial_spot * 0.005;
    double h_V = 0.001;
    double h_T = 1.0 / 365.0;

    bool calc_theta = (maturity > h_T);
    double dt_theta = calc_theta ? (maturity - h_T) / num_steps : 0.0;

    std::unique_ptr<StochasticProcess> proc_up_V(process.clone_with_vol_shift(h_V));
    std::unique_ptr<StochasticProcess> proc_down_V(process.clone_with_vol_shift(-h_V));

    double sum_base = 0.0, sum_up_S = 0.0, sum_down_S = 0.0;
    double sum_up_V = 0.0, sum_down_V = 0.0, sum_theta = 0.0;
    long iterations = num_simulations / 2;

    #pragma omp parallel reduction(+:sum_base, sum_up_S, sum_down_S, sum_up_V, sum_down_V, sum_theta)
    {
        int thread_id = omp_get_thread_num();
        Xoshiro256StarStar rng(12345ULL + static_cast<uint64_t>(thread_id));
        std::normal_distribution<double> norm(0.0, 1.0);

        std::vector<double> path_base1(num_steps + 1), path_base2(num_steps + 1);
        std::vector<double> path_up_S1(num_steps + 1), path_up_S2(num_steps + 1);
        std::vector<double> path_down_S1(num_steps + 1), path_down_S2(num_steps + 1);
        std::vector<double> path_up_V1(num_steps + 1), path_up_V2(num_steps + 1);
        std::vector<double> path_down_V1(num_steps + 1), path_down_V2(num_steps + 1);
        std::vector<double> path_theta1(num_steps + 1), path_theta2(num_steps + 1);

        #pragma omp for schedule(static)
        for (long i = 0; i < iterations; ++i) {
            State st_base1 = process.initial_state(initial_spot), st_base2 = st_base1;
            State st_up1   = process.initial_state(initial_spot + h_S), st_up2 = st_up1;
            State st_down1 = process.initial_state(initial_spot - h_S), st_down2 = st_down1;
            State st_vup1  = proc_up_V->initial_state(initial_spot), st_vup2 = st_vup1;
            State st_vdn1  = proc_down_V->initial_state(initial_spot), st_vdn2 = st_vdn1;
            State st_th1   = process.initial_state(initial_spot), st_th2 = st_th1;

            path_base1[0] = st_base1.spot; path_base2[0] = st_base2.spot;
            path_up_S1[0] = st_up1.spot;   path_up_S2[0] = st_up2.spot;
            path_down_S1[0] = st_down1.spot; path_down_S2[0] = st_down2.spot;
            path_up_V1[0] = st_vup1.spot;  path_up_V2[0] = st_vup2.spot;
            path_down_V1[0] = st_vdn1.spot; path_down_V2[0] = st_vdn2.spot;
            path_theta1[0] = st_th1.spot;  path_theta2[0] = st_th2.spot;

            for (int j = 1; j <= num_steps; ++j) {
                double z1 = norm(rng);
                double z2 = norm(rng);

                st_base1 = process.evolve_state(st_base1, dt, z1, z2);
                st_up1   = process.evolve_state(st_up1, dt, z1, z2);
                st_down1 = process.evolve_state(st_down1, dt, z1, z2);
                st_vup1  = proc_up_V->evolve_state(st_vup1, dt, z1, z2);
                st_vdn1  = proc_down_V->evolve_state(st_vdn1, dt, z1, z2);

                st_base2 = process.evolve_state(st_base2, dt, -z1, -z2);
                st_up2   = process.evolve_state(st_up2, dt, -z1, -z2);
                st_down2 = process.evolve_state(st_down2, dt, -z1, -z2);
                st_vup2  = proc_up_V->evolve_state(st_vup2, dt, -z1, -z2);
                st_vdn2  = proc_down_V->evolve_state(st_vdn2, dt, -z1, -z2);

                path_base1[j] = st_base1.spot;   path_base2[j] = st_base2.spot;
                path_up_S1[j] = st_up1.spot;     path_up_S2[j] = st_up2.spot;
                path_down_S1[j] = st_down1.spot; path_down_S2[j] = st_down2.spot;
                path_up_V1[j] = st_vup1.spot;    path_up_V2[j] = st_vup2.spot;
                path_down_V1[j] = st_vdn1.spot; path_down_V2[j] = st_vdn2.spot;

                if (calc_theta) {
                    st_th1 = process.evolve_state(st_th1, dt_theta, z1, z2);
                    st_th2 = process.evolve_state(st_th2, dt_theta, -z1, -z2);
                    path_theta1[j] = st_th1.spot;
                    path_theta2[j] = st_th2.spot;
                }
            }

            sum_base   += (option.get_payoff(path_base1)   + option.get_payoff(path_base2)) / 2.0;
            sum_up_S   += (option.get_payoff(path_up_S1)   + option.get_payoff(path_up_S2)) / 2.0;
            sum_down_S += (option.get_payoff(path_down_S1) + option.get_payoff(path_down_S2)) / 2.0;
            sum_up_V   += (option.get_payoff(path_up_V1)   + option.get_payoff(path_up_V2)) / 2.0;
            sum_down_V += (option.get_payoff(path_down_V1) + option.get_payoff(path_down_V2)) / 2.0;

            if (calc_theta) {
                sum_theta += (option.get_payoff(path_theta1) + option.get_payoff(path_theta2)) / 2.0;
            }
        }
    }

    double discount   = std::exp(-r * maturity);
    double avg_base   = (sum_base / iterations) * discount;
    double avg_up_S   = (sum_up_S / iterations) * discount;
    double avg_down_S = (sum_down_S / iterations) * discount;
    double avg_up_V   = (sum_up_V / iterations) * discount;
    double avg_down_V = (sum_down_V / iterations) * discount;

    RiskMetrics result;
    result.price = avg_base;
    result.delta = (avg_up_S - avg_down_S) / (2.0 * h_S);
    result.gamma = (avg_up_S - 2.0 * avg_base + avg_down_S) / (h_S * h_S);
    result.vega  = (avg_up_V - avg_down_V) / (2.0 * h_V);

    if (calc_theta) {
        double discount_theta = std::exp(-r * (maturity - h_T));
        double avg_theta = (sum_theta / iterations) * discount_theta;
        result.theta = (avg_theta - avg_base) / h_T;
    } else {
        result.theta = 0.0;
    }

    return result;
}

RiskSurface MonteCarloPricer::calculate_all_risks_batch(
    const std::vector<double>& spot_grid, const std::vector<double>& time_grid,
    double r, const StochasticProcess& process, const Option& option) const {
    size_t n = spot_grid.size();
    RiskSurface surface;
    surface.prices.resize(n);
    surface.deltas.resize(n);
    surface.gammas.resize(n);
    surface.vegas.resize(n);
    surface.thetas.resize(n);

    for (size_t i = 0; i < n; ++i) {
        MonteCarloPricer local_pricer(num_simulations, num_steps, time_grid[i]);
        RiskMetrics point_metrics = local_pricer.calculate_all_risks(spot_grid[i], r, process, option);
        surface.prices[i] = point_metrics.price;
        surface.deltas[i] = point_metrics.delta;
        surface.gammas[i] = point_metrics.gamma;
        surface.vegas[i]  = point_metrics.vega;
        surface.thetas[i] = point_metrics.theta;
    }
    return surface;
}

std::vector<double> MonteCarloPricer::generate_paths(double initial_spot,
                                                     const StochasticProcess& process) const {
    double dt = maturity / num_steps;
    std::vector<double> paths(num_simulations * (num_steps + 1));

    static uint64_t master_seed = []() {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) | rd();
    }();
    static std::atomic<uint64_t> call_offset{0};

    int max_threads = omp_get_max_threads();
    uint64_t current_offset = call_offset.fetch_add(max_threads);

    #pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        Xoshiro256StarStar rng(master_seed + current_offset + thread_id);
        std::normal_distribution<double> norm(0.0, 1.0);

        #pragma omp for schedule(static)
        for (long i = 0; i < num_simulations; ++i) {
            State st = process.initial_state(initial_spot);
            long row_start = i * (num_steps + 1);
            paths[row_start] = st.spot;

            for (int j = 1; j <= num_steps; ++j) {
                double z1 = norm(rng);
                double z2 = norm(rng);
                st = process.evolve_state(st, dt, z1, z2);
                paths[row_start + j] = st.spot;
            }
        }
    }
    return paths;
}
