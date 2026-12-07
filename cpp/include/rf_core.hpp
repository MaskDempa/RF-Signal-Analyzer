
#pragma once

#include <cstddef>

struct SignalFeatures {
    double rms;
    double mean_i;
    double mean_q;
    double rms_i;
    double rms_q;
    double peak_amplitude;
    double average_power;
    double dc_offset;
};

SignalFeatures analyze_iq(
    const float* i_channel,
    const float* q_channel,
    std::size_t count
);
