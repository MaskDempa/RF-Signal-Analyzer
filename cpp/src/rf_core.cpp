
#include "rf_core.hpp"

#include <cmath>
#include <stdexcept>

SignalFeatures analyze_iq(
    const float* i_channel,
    const float* q_channel,
    std::size_t count
) {
    if (i_channel == nullptr || q_channel == nullptr) {
        throw std::invalid_argument("IQ data pointer is null");
    }

    if (count == 0) {
        throw std::invalid_argument("Signal is empty");
    }

    double sum_i = 0.0;
    double sum_q = 0.0;
    double sum_i_squared = 0.0;
    double sum_q_squared = 0.0;
    double sum_power = 0.0;
    double peak = 0.0;

    for (std::size_t n = 0; n < count; ++n) {
        const double i = i_channel[n];
        const double q = q_channel[n];

        if (!std::isfinite(i) || !std::isfinite(q)) {
            throw std::invalid_argument(
                "Signal contains non-finite values"
            );
        }

        const double power = i * i + q * q;
        const double amplitude = std::sqrt(power);

        sum_i += i;
        sum_q += q;

        sum_i_squared += i * i;
        sum_q_squared += q * q;

        sum_power += power;

        if (amplitude > peak) {
            peak = amplitude;
        }
    }

    const double mean_i = sum_i / count;
    const double mean_q = sum_q / count;
    const double average_power = sum_power / count;

    return {
        std::sqrt(average_power),
        mean_i,
        mean_q,
        std::sqrt(sum_i_squared / count),
        std::sqrt(sum_q_squared / count),
        peak,
        average_power,
        std::sqrt(mean_i * mean_i + mean_q * mean_q)
    };
}
