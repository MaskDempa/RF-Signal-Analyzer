
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "rf_core.hpp"

#include <stdexcept>

namespace py = pybind11;

PYBIND11_MODULE(_rf_core, module) {
    module.doc() = "C++ core for RF Signal Analyzer";

    module.def(
        "analyze_iq",
        [](py::array_t<float,
            py::array::c_style | py::array::forcecast> signal) {

            auto info = signal.request();

            if (info.ndim != 2 || info.shape[0] != 2) {
                throw std::invalid_argument(
                    "Expected IQ signal with shape (2, N)"
                );
            }

            const auto count =
                static_cast<std::size_t>(info.shape[1]);

            const float* data =
                static_cast<const float*>(info.ptr);

            const SignalFeatures result = analyze_iq(
                data,
                data + count,
                count
            );

            py::dict output;

            output["rms"] = result.rms;
            output["mean_i"] = result.mean_i;
            output["mean_q"] = result.mean_q;
            output["rms_i"] = result.rms_i;
            output["rms_q"] = result.rms_q;
            output["peak_amplitude"] = result.peak_amplitude;
            output["average_power"] = result.average_power;
            output["dc_offset"] = result.dc_offset;

            return output;
        },
        "Calculate statistical features of an IQ signal"
    );
}
