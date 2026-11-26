#pragma once

// Inkling-2's Q8 dense weights. Only the codes and the FP16 scale per 32 values survive
// loading. Programs borrow these immutable device views from the Model.
#include "models/inkling2/model.h"
#include "ninfer/ops/projection_fp32.h"

namespace ninfer::models::inkling2 {

class DenseWeightsQ8 {
public:
    DenseWeightsQ8(const artifact::Reader& reader, const Model& model, DenseQ8 form, cudaStream_t stream);
    DenseWeightsQ8(const DenseWeightsQ8&)            = delete;
    DenseWeightsQ8& operator=(const DenseWeightsQ8&) = delete;

    [[nodiscard]] DenseQ8 form() const noexcept { return form_; }
    [[nodiscard]] const ops::Q8Weight* find(WeightId id) const noexcept;
    [[nodiscard]] const ops::Q8Weight& head() const { return by_id_.at(head_id_.index); }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::uint64_t source_bytes() const noexcept { return source_bytes_; }
    [[nodiscard]] std::size_t staging_bytes() const noexcept { return staging_bytes_; }
    [[nodiscard]] double load_seconds() const noexcept { return load_seconds_; }

private:
    DenseQ8 form_;
    WeightId head_id_;
    std::vector<DeviceBuffer> memory_;
    std::vector<ops::Q8Weight> by_id_;
    std::size_t bytes_ = 0, staging_bytes_ = 0;
    std::uint64_t source_bytes_ = 0;
    double load_seconds_ = 0.0;
};

} // namespace ninfer::models::inkling2
