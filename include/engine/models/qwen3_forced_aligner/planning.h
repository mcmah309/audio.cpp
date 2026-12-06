#pragma once

#include "engine/models/qwen3_asr/assets.h"
#include "engine/framework/runtime/session.h"

#include <memory>

namespace engine::models::qwen3_forced_aligner {

struct AlignmentWorkspace {
    uint64_t encoder_bytes = 0;
    uint64_t classification_bytes = 0;
};

// Numeric bounds shared with inference after the native frontend and prompt
// builder have determined the dimensions of the actual GPU graphs.
AlignmentWorkspace alignment_workspace(const qwen3_asr::Qwen3ASRConfig & config,
    uint64_t frames, uint64_t tokens, uint64_t prompt_rows);

// CPU-only metadata/token inspection; no inference weights or graphs are loaded.
std::unique_ptr<runtime::IVoiceTaskSession> make_planning_session(
    const runtime::SessionOptions & options,
    std::shared_ptr<const engine::models::qwen3_asr::Qwen3ASRAssets> assets);

}  // namespace engine::models::qwen3_forced_aligner
