#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/runtime/session.h"
#include "engine/models/supertonic/assets.h"
#include "engine/models/supertonic/session.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

namespace engine::models::supertonic {

enum class SupertonicRuntimeMode { Standard, DurationOnly, BoundedPassage };

struct SupertonicPassageResult {
    std::size_t prompt_tokens;
    std::size_t samples;
    std::optional<runtime::AudioBuffer> audio;
};

class SupertonicRuntime {
public:
    SupertonicRuntime(
        std::shared_ptr<const SupertonicAssets> assets,
        core::BackendConfig backend_config,
        assets::TensorStorageType weight_storage_type,
        std::size_t style_cache_slots,
        SupertonicRuntimeMode mode);
    ~SupertonicRuntime();

    runtime::AudioBuffer synthesize(
        const std::string & text,
        const SupertonicGenerationOptions & options,
        const SupertonicTextTokenizer & tokenizer);

    /// Predict or synthesize a single unpadded passage using the CPU duration predictor.
    /// An absent or insufficient sample limit returns the prediction without allocating synthesis graphs.
    SupertonicPassageResult run_passage(
        const std::string & text,
        const SupertonicGenerationOptions & options,
        const SupertonicTextTokenizer & tokenizer,
        std::optional<std::size_t> max_samples,
        std::optional<std::size_t> expected_prompt_tokens);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace engine::models::supertonic
