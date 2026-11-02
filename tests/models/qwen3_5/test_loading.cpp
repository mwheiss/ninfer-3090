#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/load/bindings.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <string_view>

namespace {

using namespace ninfer;
using namespace ninfer::models;
namespace qwen = ninfer::models::qwen3_5;
using namespace ninfer::test::artifact_fixture;

Json added_token(int id, const std::string& content) {
    return {{"id", id},        {"content", content}, {"special", true},    {"single_word", false},
            {"lstrip", false}, {"rstrip", false},    {"normalized", false}};
}

struct ModelFixture {
    Fixture file;

    void tensor(const std::string& id, std::vector<std::uint64_t> shape, QType format = QType::BF16,
                QuantLayout layout = QuantLayout::Contiguous) {
        const auto geometry = weight_geometry(format, layout, shape);
        const auto offset   = (file.payload.size() + 255) / 256 * 256;
        file.payload.resize(offset + geometry.bytes);
        if (format == QType::NVFP4) {
            put_word(file.payload, offset + geometry.divisor_offset, 0x3f800000, 4);
        }
        file.root["objects"].push_back({{"id", id},
                                        {"kind", "tensor"},
                                        {"shape", shape},
                                        {"format", artifact::format_name(format)},
                                        {"layout", artifact::layout_name(layout)},
                                        {"offset", offset},
                                        {"bytes", geometry.bytes}});
    }

    void resource(const std::string& role, const std::string& bytes) {
        const auto offset = file.payload.size();
        for (const auto byte : bytes) { file.payload.push_back(std::byte(byte)); }
        file.root["objects"].push_back({{"id", role},
                                        {"kind", "resource"},
                                        {"encoding", "raw_bytes_v1"},
                                        {"offset", offset},
                                        {"bytes", bytes.size()}});
        file.root["components"]["text"]["resources"][role] = role;
    }

    void use(const std::string& name, const std::string& input, std::optional<int> divisor = {}) {
        Json value{{"parameter", name}, {"input", input}, {"activation_policy", "AllowA4"}};
        if (divisor) {
            value["auxiliaries"] = {
                {"activation_input_divisor",
                 {{"parts", Json::array({{{"object", "calibration"},
                                          {"range", {*divisor, *divisor + 1}}}})}}}};
        }
        file.root["uses"].push_back(value);
    }

    void parameter(const std::string& name, std::vector<std::uint64_t> shape,
                   const std::string& input = {}) {
        tensor(name, shape);
        file.root["bindings"][name] = {{"object", name}};
        if (!input.empty()) { use(name, input); }
    }

    ModelFixture() {
        file.payload.clear();
        file.root = {{"components",
                      {{"text",
                        {{"config",
                          {{"architectures", {"Qwen3_5ForCausalLM"}},
                           {"model_type", "qwen3_5_text"},
                           {"hidden_size", 128},
                           {"vocab_size", 272},
                           {"num_hidden_layers", 1},
                           {"max_position_embeddings", 128},
                           {"tie_word_embeddings", true},
                           {"rms_norm_eps", 1e-6},
                           {"layer_types", {"full_attention"}},
                           {"num_attention_heads", 2},
                           {"num_key_value_heads", 1},
                           {"head_dim", 8},
                           {"intermediate_size", 24},
                           {"rope_parameters",
                            {{"rope_theta", 10000},
                             {"partial_rotary_factor", 0.5},
                             {"mrope_section", {1, 1, 0}}}}}}}}}},
                     {"objects", Json::array()},
                     {"bindings", Json::object()},
                     {"uses", Json::array()},
                     {"metadata", {{"name", "a-user-trained-model"}}}};
        tensor("embedding-storage", {272, 128});
        file.root["bindings"]["text/token_embedding"] = {{"object", "embedding-storage"}};
        file.root["bindings"]["text/output_head"]     = {{"object", "embedding-storage"}};
        use("text/output_head", "text/final_hidden");
        parameter("text/final_norm", {128});
        const std::string p = "text/layers/0/";
        parameter(p + "input_norm", {128});
        parameter(p + "post_attention_norm", {128});
        tensor("mixer-storage", {128, 128}, QType::NVFP4, QuantLayout::BlockScaleK16M128x4);
        tensor("calibration", {2}, QType::FP32);
        const auto calibration = file.root["objects"].back()["offset"].get<std::size_t>();
        put_word(file.payload, calibration, 0x40000000, 4);
        put_word(file.payload, calibration + 4, 0x40400000, 4);
        const std::array roles = {"query", "key", "gate", "value"};
        const std::array rows  = {0, 16, 24, 40, 48};
        for (std::size_t i = 0; i < roles.size(); ++i) {
            const auto name             = p + "attention/" + roles[i];
            file.root["bindings"][name] = {
                {"parts", Json::array({{{"object", "mixer-storage"},
                                        {"range", {rows[i] * 128, rows[i + 1] * 128}}}})}};
            use(name, p + "mixer_input", i < 2 ? 0 : 1);
        }
        parameter(p + "attention/query_norm", {8});
        parameter(p + "attention/key_norm", {8});
        parameter(p + "attention/output", {128, 16}, p + "attention/gated_output");
        parameter(p + "mlp/gate", {24, 128}, p + "ffn_input");
        parameter(p + "mlp/up", {24, 128}, p + "ffn_input");
        tensor("down-storage", {128, 24}, QType::Q6_G64_FP16, QuantLayout::RowSplit);
        file.root["bindings"][p + "mlp/down"] = {{"object", "down-storage"}};
        use(p + "mlp/down", p + "mlp/product");

        Json vocab    = Json::object();
        unsigned next = 256;
        for (unsigned byte = 0; byte < 256; ++byte) {
            const bool visible =
                (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            const unsigned cp = visible ? byte : next++;
            std::string token;
            if (cp < 128) {
                token.push_back(static_cast<char>(cp));
            } else {
                token.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                token.push_back(static_cast<char>(0x80 | (cp & 63)));
            }
            vocab[token] = byte;
        }
        Json added                = Json::array();
        Json decoder              = Json::object();
        const std::array specials = {"<|endoftext|>",  "<|im_start|>",  "<|im_end|>",
                                     "<think>",        "</think>",      "<|vision_start|>",
                                     "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"};
        for (std::size_t i = 0; i < specials.size(); ++i) {
            const auto token = added_token(static_cast<int>(256 + i), specials[i]);
            if (i < 8) { added.push_back(token); }
            decoder[std::to_string(256 + i)] = token;
        }
        resource("tokenizer.json",
                 Json{{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
                      {"added_tokens", added}}
                     .dump());
        resource("tokenizer_config.json", Json{{"added_tokens_decoder", decoder}}.dump());
        resource("generation_config.json", Json{{"eos_token_id", {256, 258}}}.dump());
        resource("chat_template.jinja", "a user-provided template, preserved as data");
        file.root["files"] =
            Json::array({{{"path", nullptr}, {"payload_bytes", file.payload.size()}}});
    }
};

void logical_data_and_instances() {
    ModelFixture fixture;
    fixture.file.root["components"]["vision"] = {{"config", Json::object()}, {"target", "text"}};
    fixture.file.root["components"]["text"]["config"]["rope_parameters"]["partial_rotary_factor"] =
        0.4999999999;
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    auto plan = qwen::plan_load(reader);
    require(plan.config().text.rope_parameters->partial_rotary_factor == 0.5F &&
                plan.config().text.rope_parameters->rotary_dim == 4,
            "rotary width was derived before normalizing the PositiveF32 config value");
    require(plan.config().text.architecture == Architecture::Qwen3_5 &&
                plan.config().text.hidden_size == 128,
            "binding chose a checkpoint-specific geometry");
    require(plan.resources().public_token_count == 265 &&
                plan.resources().tokenizer->encode("<|video_pad|>") == std::vector<int>{264},
            "tokenizer_config added tokens were not included in the public domain");
    const auto& attention = std::get<qwen::AttentionWeights>(plan.weights().text.layers[0].mixer);
    const auto& query     = plan.parameter(attention.query);
    const auto& gate      = plan.parameter(attention.gate);
    require(query.binding.parts[0].object == gate.binding.parts[0].object &&
                query.binding.parts[0].begin == 0 && gate.binding.parts[0].begin == 24 * 128,
            "Q/gate logical row correspondence changed");
    require(plan.uses(attention.query)[0].activation_input_divisor == 2.0F &&
                plan.uses(attention.gate)[0].activation_input_divisor == 3.0F,
            "shared-parent Uses contaminated one another");
    require(plan.parameter(plan.weights().text.token_embedding).binding.parts[0].object ==
                plan.parameter(plan.weights().text.output_head).binding.parts[0].object,
            "explicit shared embedding/head did not bind the same parent");
    const auto capacity = plan.materialization().device_capacity(0);
    require(!plan.weights().vision && plan.resources().preprocessor_config_json.empty(),
            "unused Vision was required");
    rejects([&] { (void)qwen::plan_load(reader, {.vision = true}); },
            "incomplete selected Vision was accepted");
    rejects([&] { (void)qwen::plan_load(reader, {.speculative = SpeculativeBackend::Mtp}); },
            "absent MTP was accepted");
    // --hot-embedding-rows reads a Q4_G64_FP16 table's planes; this fixture's table is another
    // format (and shared with the head), and a row count above the vocabulary is refused first.
    rejects<std::invalid_argument>(
        [&] { (void)qwen::plan_load(reader, {.hot_embedding_rows = 8}); },
        "--hot-embedding-rows was accepted for a token embedding that is not Q4_G64_FP16");
    rejects<std::invalid_argument>(
        [&] { (void)qwen::plan_load(reader, {.hot_embedding_rows = 1U << 30}); },
        "--hot-embedding-rows above the vocabulary was accepted");

    fixture.file.root["metadata"]["name"] = "another-training-run-and-recipe";
    fixture.file.root["components"]["text"]["config"]["num_hidden_layers"] = 2;
    fixture.file.root["components"]["text"]["config"]["layer_types"]       = {"full_attention",
                                                                              "full_attention"};
    const auto original_bindings = fixture.file.root["bindings"];
    for (const auto& [name, binding] : original_bindings.items()) {
        if (name.starts_with("text/layers/0/")) {
            auto second = name;
            second.replace(12, 1, "1");
            fixture.file.root["bindings"][second] = binding;
        }
    }
    const auto original_uses = fixture.file.root["uses"];
    for (auto use : original_uses) {
        auto parameter = use["parameter"].get<std::string>();
        if (parameter.starts_with("text/layers/0/")) {
            auto input = use["input"].get<std::string>();
            parameter.replace(12, 1, "1");
            input.replace(12, 1, "1");
            use["parameter"] = parameter;
            use["input"]     = input;
            fixture.file.root["uses"].push_back(use);
        }
    }
    fixture.file.write();
    artifact::Reader changed(fixture.file.entry);
    auto expanded = qwen::plan_load(changed);
    require(expanded.weights().text.layers.size() == 2 &&
                expanded.config().text.compact_layer_indices == std::vector<std::uint32_t>{0, 1},
            "config did not drive layer geometry and compact indices");
    require(expanded.materialization().device_capacity(0) == capacity,
            "cross-layer sharing duplicated parent storage");

    // --devices: each stage owns whole layers. The two layers of this fixture share every parent
    // object, so putting them on different stages cannot be satisfied and must be refused rather
    // than left living on one of the two devices.
    rejects<artifact::ArtifactError>(
        [&] { (void)qwen::plan_load(changed, {.ranks = 2}); },
        "layers that share parent storage were split across stages");
    rejects<std::invalid_argument>(
        [&] { (void)qwen::plan_load(changed, {.ranks = 5}); },
        "a split with more devices than layers was accepted");
    rejects<std::invalid_argument>(
        [&] { (void)qwen::plan_load(changed, {.ranks = 2, .stage_layers = {1}}); },
        "--stage-layers with the wrong number of counts was accepted");
    rejects<std::invalid_argument>(
        [&] { (void)qwen::plan_load(changed, {.ranks = 2, .stage_layers = {2, 1}}); },
        "--stage-layers that overshoot the model were accepted");
    rejects<std::invalid_argument>(
        [&] { (void)qwen::plan_load(changed, {.stage_layers = {2}}); },
        "--stage-layers without a multi-device split was accepted");
}

void overlay_decoder_backing() {
    ModelFixture fixture;
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    artifact::Binder binder(reader);
    qwen::loading::Bindings bindings(binder);
    const auto config = qwen::parse_config(reader.directory(), {});
    qwen::ModelWeights weights;
    weights.text = qwen::loading::bind_text(bindings, config.text, {}, StagePlan(1));
    const auto count = bindings.weights.size();
    qwen::loading::apply_vision_overlay_placement(bindings, weights, {count, count},
                                                 {count, count});
    const auto plan = std::move(binder).finish(16ULL * 1024 * 1024);
    const auto endpoint = bindings.at(weights.text.output_head).reference.binding.parts[0].object;
    const auto find = [&](artifact::ObjectHandle object) -> const artifact::DevicePlacement& {
        const auto it = std::find_if(plan.device_objects.begin(), plan.device_objects.end(),
                                     [&](const auto& placement) { return placement.object == object; });
        require(it != plan.device_objects.end(), "overlay lost a device weight");
        return *it;
    };
    for (const auto id : qwen::loading::layer_weights(weights.text.layers[0])) {
        for (const auto& part : bindings.at(id).reference.binding.parts) {
            const auto& placement = find(part.object);
            require(placement.rank == 0 && placement.offset >= plan.evictable_tail_offset,
                    "compact endpoints leave decoder storage unavailable for overlay fallback");
            require(placement.offset + placement.bytes <= find(endpoint).offset,
                    "overlay borrowed decoder storage before the preferred endpoint weights");
        }
    }
    require(std::count_if(plan.device_objects.begin(), plan.device_objects.end(),
                          [&](const auto& placement) { return placement.object == endpoint; }) == 1,
            "overlay duplicated a shared embedding/output-head parent");
}

void packed_expert_stage_sizing() {
    const auto populate = [](ModelFixture& fixture, bool packed) {
        constexpr std::uint32_t layers  = 8;
        constexpr std::uint32_t experts = 256;
        auto& config                    = fixture.file.root["components"]["text"]["config"];
        config["architectures"]         = {"Qwen3_5MoeForCausalLM"};
        config["model_type"]            = "qwen3_5_moe_text";
        config["num_hidden_layers"]     = layers;
        config["layer_types"]           = std::vector<std::string>(layers, "full_attention");
        config.erase("intermediate_size");
        config["num_experts"]                     = experts;
        config["num_experts_per_tok"]             = 4;
        config["moe_intermediate_size"]           = 24;
        config["shared_expert_intermediate_size"] = 24;
        auto& bindings                            = fixture.file.root["bindings"];
        for (auto it = bindings.begin(); it != bindings.end();) {
            if (it.key().starts_with("text/layers/")) {
                it = bindings.erase(it);
            } else {
                ++it;
            }
        }
        Json uses = Json::array();
        for (const auto& use : fixture.file.root["uses"]) {
            if (!use.at("parameter").get<std::string>().starts_with("text/layers/")) {
                uses.push_back(use);
            }
        }
        fixture.file.root["uses"] = std::move(uses);
        Json objects              = Json::array();
        for (const auto& object : fixture.file.root["objects"]) {
            if (object.at("kind") == "resource" || object.at("id") == "embedding-storage" ||
                object.at("id") == "text/final_norm") {
                objects.push_back(object);
            }
        }
        fixture.file.root["objects"] = std::move(objects);
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            const auto p = "text/layers/" + std::to_string(layer) + "/";
            fixture.parameter(p + "input_norm", {128});
            fixture.parameter(p + "post_attention_norm", {128});
            for (const auto* role : {"query", "gate", "key", "value"}) {
                const std::uint64_t rows =
                    std::string_view(role) == "query" || std::string_view(role) == "gate" ? 16 : 8;
                fixture.parameter(p + "attention/" + role, {rows, 128}, p + "mixer_input");
            }
            fixture.parameter(p + "attention/query_norm", {8});
            fixture.parameter(p + "attention/key_norm", {8});
            fixture.parameter(p + "attention/output", {128, 16}, p + "attention/gated_output");
            fixture.parameter(p + "moe/router", {experts, 128}, p + "ffn_input");
            fixture.parameter(p + "moe/shared_score", {1, 128}, p + "ffn_input");
            for (const auto* role : {"gate", "up", "down"}) {
                const bool down                        = std::string_view(role) == "down";
                const std::vector<std::uint64_t> shape = down ? std::vector<std::uint64_t>{128, 24}
                                                              : std::vector<std::uint64_t>{24, 128};
                const auto bank                        = p + "moe/" + role + "-bank";
                if (packed) { fixture.tensor(bank, {experts, shape[0], shape[1]}); }
                for (std::uint32_t expert = 0; expert < experts; ++expert) {
                    const auto ep        = p + "moe/experts/" + std::to_string(expert) + "/";
                    const auto parameter = ep + role;
                    const auto input     = down ? ep + "product" : p + "ffn_input";
                    if (packed) {
                        const std::uint64_t elements = shape[0] * shape[1];
                        bindings[parameter]          = {
                            {"parts",
                             Json::array(
                                 {{{"object", bank},
                                   {"range", {expert * elements, (expert + 1) * elements}}}})}};
                        fixture.use(parameter, input);
                    } else {
                        fixture.parameter(parameter, shape, input);
                    }
                }
                fixture.parameter(p + "moe/shared/" + role, shape,
                                  down ? p + "moe/shared/product" : p + "ffn_input");
            }
        }
        fixture.file.root["files"][0]["payload_bytes"] = fixture.file.payload.size();
        fixture.file.write();
    };
    ModelFixture unpacked;
    ModelFixture packed;
    populate(unpacked, false);
    populate(packed, true);
    artifact::Reader separate(unpacked.file.entry);
    artifact::Reader stacked(packed.file.entry);
    const std::array<std::array<std::uint64_t, 2>, 3> budgets{
        {{4ULL << 30, 8ULL << 30}, {8ULL << 30, 4ULL << 30}, {8ULL << 30, 8ULL << 30}}};
    const qwen::StageSizing sizing{.kv_storage = KvCacheStorage::BFloat16, .state_slots = 2};
    for (const auto& free : budgets) {
        const auto expected = qwen::default_stage_layers(separate, {}, sizing, free);
        const auto actual   = qwen::default_stage_layers(stacked, {}, sizing, free);
        require(actual == expected,
                "packing experts into shared physical parents changed the stage memory split");
    }
}

void native_uses() {
    const std::array<std::uint64_t, 2> shape{128, 64};
    const auto geometry = weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, shape);
    std::vector<std::byte> bytes(geometry.bytes);
    const WeightParent parent{geometry, bytes.data(), 8.0F};
    const WeightView gate{{64, 64}, {{&parent, 0, 4096}}};
    const WeightView up{{64, 64}, {{&parent, 4096, 8192}}};
    const auto joined = ops::prepare_linear_swiglu_weight({gate, ops::LinearPolicy::AllowA4, 2.0F},
                                                          {up, ops::LinearPolicy::AllowA8, 2.0F});
    require(joined.policy == ops::LinearPolicy::AllowA8 && joined.weight.payload == bytes.data() &&
                joined.weight.n == 128 && joined.weight.weight_scale_divisor == 8.0F &&
                joined.weight.input_scale_divisor == 2.0F,
            "shared quantization did not intersect Uses or preserve the complete parent");
    const WeightView full{{128, 64}, {{&parent, 0, 8192}}};
    for (const auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
        const auto no_aux = ops::prepare_linear_weight({full, policy});
        require(no_aux.policy == policy && no_aux.weight.payload == bytes.data(),
                "non-A4 NVFP4 use required an unused activation divisor");
        const auto mixed = ops::prepare_linear_swiglu_weight(
            {gate, ops::LinearPolicy::AllowA4, 2.0F}, {up, policy});
        require(mixed.policy == policy, "combined use required an unused child auxiliary");
        rejects<std::invalid_argument>(
            [&] { (void)ops::prepare_linear_weight({full, policy, 0.0F}); },
            "present activation divisor was accepted without value validation");
    }
    rejects<std::invalid_argument>(
        [&] { (void)ops::prepare_linear_weight({full, ops::LinearPolicy::AllowA4}); },
        "A4 NVFP4 use accepted a missing activation divisor");
    const auto a16 = ops::prepare_linear_swiglu_weight({gate, ops::LinearPolicy::A16Only, 2.0F},
                                                       {up, ops::LinearPolicy::AllowA4, 3.0F});
    require(a16.policy == ops::LinearPolicy::A16Only && a16.weight.input_scale_divisor == 2.0F,
            "A16-only use intersection rejected independent unused activation divisors");
    const auto second = ops::prepare_linear_weight({full, ops::LinearPolicy::A16Only, 3.0F});
    const auto first  = ops::prepare_linear_weight({full, ops::LinearPolicy::AllowA4, 2.0F});
    require(first.weight.input_scale_divisor == 2.0F && second.weight.input_scale_divisor == 3.0F &&
                first.policy == ops::LinearPolicy::AllowA4 &&
                second.policy == ops::LinearPolicy::A16Only && parent.weight_scale_divisor == 8.0F,
            "preparing one use modified another use or its shared parent");
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_linear_swiglu_weight({gate, ops::LinearPolicy::AllowA4, 2.0F},
                                                    {up, ops::LinearPolicy::AllowA4, 3.0F});
        },
        "one native activation silently used differing divisors");
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_linear_swiglu_weight({up, ops::LinearPolicy::A16Only, 2.0F},
                                                    {gate, ops::LinearPolicy::A16Only, 2.0F});
        },
        "reordered parent regions silently changed fused gate/up row order");
    const WeightView short_gate{{64, 64}, {{&parent, 0, 4032}}};
    const WeightView long_up{{64, 64}, {{&parent, 4032, 8192}}};
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_linear_swiglu_weight({short_gate, ops::LinearPolicy::A16Only, 2.0F},
                                                    {long_up, ops::LinearPolicy::A16Only, 2.0F});
        },
        "combined coverage hid an incorrect gate/up boundary");
}

void invalid_model_data() {
    ModelFixture fixture;
    const Json original = fixture.file.root;
    const auto bad      = [&](auto mutate) {
        fixture.file.root = original;
        mutate(fixture.file.root);
        fixture.file.write();
        rejects(
            [&] {
                artifact::Reader reader(fixture.file.entry);
                (void)qwen::plan_load(reader);
            },
            "invalid model data was accepted");
    };
    bad([](Json& root) { root["components"]["text"]["config"]["layer_types"] = Json::array(); });
    bad([](Json& root) { root["components"]["text"]["config"]["num_key_value_heads"] = 3; });
    bad([](Json& root) {
        root["components"]["text"]["config"]["rope_parameters"]["mrope_section"] = {0, 2, 0};
    });
    bad([](Json& root) {
        root["bindings"]["text/layers/0/attention/query"]["parts"][0]["range"] = {0, 8 * 128};
    });
    bad([](Json& root) { root["uses"][1].erase("activation_policy"); });
    bad([](Json& root) { root["components"]["text"]["config"]["vocab_size"] = 264; });
}

} // namespace

int main() {
    try {
        logical_data_and_instances();
        overlay_decoder_backing();
        packed_expert_stage_sizing();
        native_uses();
        invalid_model_data();
        std::cout << "model config, binding, resources and Use checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
