#include "models/inkling2/program/dense_q8.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <stdexcept>
#include <tuple>

namespace ninfer::models::inkling2 {

DenseWeightsQ8::DenseWeightsQ8(const artifact::Reader& reader, const Model& model, DenseQ8 form, cudaStream_t stream)
    : form_(form), head_id_(model.weights().head) {
    const auto started = std::chrono::steady_clock::now();
    const auto sources = model.dense_sources(reader, form);
    // One tile of complete rows. Even the vocabulary head never needs a whole BF16 allocation.
    constexpr std::size_t tile_bytes = 8U << 20;
    PinnedHostBuffer host(tile_bytes);
    DeviceBuffer device(tile_bytes);
    staging_bytes_ = tile_bytes;
    std::map<std::tuple<std::uint64_t, int, int>, ops::Q8Weight> shared;
    for (const auto& s : sources) {
        const auto key = std::tuple{s.offset, s.rows, s.cols};
        auto [entry, inserted] = shared.try_emplace(key);
        if (inserted) {
            const std::size_t values = static_cast<std::size_t>(s.rows) * s.cols;
            const std::size_t scale_offset = (values + 255) / 256 * 256;
            auto& buffer = memory_.emplace_back(scale_offset + values / 32 * sizeof(std::uint16_t));
            auto* codes = static_cast<std::int8_t*>(buffer.p);
            auto* scales = reinterpret_cast<std::uint16_t*>(codes + scale_offset);
            const int tile_rows = static_cast<int>(tile_bytes / (2 * static_cast<std::size_t>(s.cols)));
            if (tile_rows == 0) { throw std::invalid_argument("inkling2: dense Q8 row exceeds staging capacity"); }
            for (int row = 0; row < s.rows;) {
                const int rows = std::min(tile_rows, s.rows - row);
                const std::size_t first = static_cast<std::size_t>(row) * s.cols;
                const std::size_t bytes = static_cast<std::size_t>(rows) * s.cols * 2;
                reader.read_into(s.offset + first * 2, {static_cast<std::byte*>(host.data()), bytes});
                CUDA_CHECK(cudaMemcpyAsync(device.p, host.data(), bytes, cudaMemcpyHostToDevice, stream));
                ops::quantize_q8_g32(Tensor(device.p, DType::BF16, {s.cols, rows}), codes + first, scales + first / 32, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream)); // before either staging buffer is reused
                row += rows;
            }
            entry->second = {codes, scales, s.cols, s.rows};
            bytes_ += buffer.bytes;
            source_bytes_ += values * 2;
        }
        if (s.id.index >= by_id_.size()) { by_id_.resize(s.id.index + 1); }
        by_id_[s.id.index] = entry->second;
    }
    load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

const ops::Q8Weight* DenseWeightsQ8::find(WeightId id) const noexcept {
    return id.index < by_id_.size() && by_id_[id.index].values != nullptr ? &by_id_[id.index] : nullptr;
}

} // namespace ninfer::models::inkling2
