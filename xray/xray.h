#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <string>
#include <vector>

constexpr int32_t XRAY_VEC_SAMPLE_DIM = 64;
constexpr int32_t XRAY_LENS_TOP_K = 5;
constexpr int32_t XRAY_ROUTE_MAX_K = 16;
constexpr int32_t XRAY_ATTN_TOP_K = 16;

enum class xray_event_type : uint8_t {
    run_start,
    phase,
    prefill_progress,
    layer,
    vec_sample,
    matmul,
    lens,
    route,
    attn,
    token,
    stop,
};

enum class xray_phase : uint8_t { prefill, decode };
enum class xray_capture_mode : uint8_t { off, light, full };

struct xray_graph_capabilities {
    bool probed = false;
    int32_t n_layers = 0;
    int32_t hidden_size = 0;
    int32_t n_experts = 0;
    int32_t n_experts_used = 0;
    bool has_l_out = false;
    bool has_attn_residual = false;
    bool has_ffn_out = false;
    bool has_matmul_weights = false;
    bool has_moe_route = false;
    bool has_result_norm = false;
    bool has_result_output = false;
};

struct xray_lens_top_item {
    int32_t token_id;
    float prob;
    char token_text[32];
};

struct xray_lens_layer_result {
    int32_t layer;
    int32_t count;
    xray_lens_top_item top[XRAY_LENS_TOP_K];
};

struct xray_weight_heatmap {
    bool ok = false;
    std::string error;
    std::string name;
    std::string dtype;
    int64_t dim0 = 0;
    int64_t dim1 = 0;
    int32_t rows = 0;
    int32_t cols = 0;
    float min_val = 0.0f;
    float max_val = 0.0f;
    std::vector<float> values;
};

struct xray_event_record {
    uint64_t seq;
    uint64_t timestamp_ms;
    int32_t run_id;
    int32_t slot_id;
    int32_t prompt_tokens;
    int32_t cached_tokens;
    int32_t prompt_tokens_processed;
    int32_t prefill_processed;
    int32_t prefill_total;
    int32_t token_index;
    int32_t token_id;
    int32_t generated_tokens;
    int32_t layer_index;
    float norm;
    float mean;
    float std_dev;
    float max_abs;
    float duration_ms;
    float vec_sample[XRAY_VEC_SAMPLE_DIM];
    int32_t lens_count;
    xray_lens_top_item lens_top[XRAY_LENS_TOP_K];
    int32_t route_count;
    int32_t route_experts[XRAY_ROUTE_MAX_K];
    float route_weights[XRAY_ROUTE_MAX_K];
    int32_t attn_kv_len;
    int32_t attn_count;
    int32_t attn_pos[XRAY_ATTN_TOP_K];
    float attn_weights[XRAY_ATTN_TOP_K];
    xray_event_type type;
    xray_phase phase;
    xray_capture_mode capture_mode;
    xray_graph_capabilities caps;
    char stop_reason[24];
    char node_kind[32];
    char tensor_name[64];
};

// Initialize X-Ray flags from environment:
// XRAY_EVENTS, XRAY_EVENTS_TOKEN_IDS, XRAY_CAPTURE, XRAY_MATMUL, XRAY_ATTN_RESIDUAL, XRAY_LENS, XRAY_DUMP_NAMES.
void xray_initialize();
void * xray_callback_user_data();
bool xray_names_pending();
void xray_begin_decode_step(int32_t run_id = -1, int32_t slot_id = -1, int32_t token_index = 0, bool single_token_decode = false);
void xray_end_decode_step();

// Graph evaluation callback (called during ask=true and, if requested, ask=false).
bool xray_eval_callback(struct ggml_tensor * tensor, bool ask, void * user_data);

// Opt-in, bounded event pipe. Producers only copy fixed-size records into a ring buffer.
bool xray_event_stream_enabled();
bool xray_event_token_ids_enabled();
bool xray_matmul_enabled();
bool xray_attn_residual_enabled();
bool xray_attn_weights_enabled();
bool xray_lens_enabled();
xray_capture_mode xray_get_capture_mode();
const char * xray_capture_mode_name(xray_capture_mode mode);
xray_graph_capabilities xray_get_graph_capabilities();
bool xray_event_stream_claim();
void xray_event_stream_release();
bool xray_event_pop(xray_event_record & event);
bool xray_event_wait(uint32_t timeout_ms);
uint64_t xray_event_dropped();
uint64_t xray_monotonic_ms();
void xray_event_run_start(int32_t run_id, int32_t slot_id, int32_t prompt_tokens);
void xray_event_phase_changed(int32_t run_id, int32_t slot_id, xray_phase phase, int32_t cached_tokens = 0, int32_t prompt_tokens_processed = 0);
void xray_event_prefill_progress(int32_t run_id, int32_t slot_id, int32_t processed, int32_t total);
void xray_event_lens(int32_t run_id, int32_t slot_id, int32_t token_index, const xray_lens_layer_result & lens);
void xray_event_token(int32_t run_id, int32_t slot_id, int32_t token_index, int32_t token_id);
void xray_event_stop(int32_t run_id, int32_t slot_id, int32_t generated_tokens, const char * reason);

// Compute Logit Lens on sampled layers captured during the last single-token decode step (run after llama_synchronize).
std::vector<xray_lens_layer_result> xray_compute_logit_lens();

// On-demand downsampled weight heatmap (up to max_size x max_size, dequantized via ggml type traits).
xray_weight_heatmap xray_get_weight_heatmap(const std::string & tensor_name, int32_t max_size = 64);

// Stage E: Non-destructive in-RAM per-layer gain/mute & full-dim activation steering (never touches .gguf on disk).
struct xray_steer_status {
    bool active = false;
    float alpha = 0.0f;
    int32_t layer_min = 0;
    int32_t layer_max = 999;
    int32_t vector_layers = 0;
    int32_t gain_overrides = 0;
    int32_t neuron_overrides = 0;
    std::string record_side = "none";
};

xray_steer_status xray_steer_get_status();
xray_steer_status xray_steer_set_gain(int32_t layer, float gain);
xray_steer_status xray_steer_set_neuron(int32_t layer, int32_t neuron, float delta);
xray_steer_status xray_steer_set_alpha(float alpha, int32_t layer_min, int32_t layer_max);
xray_steer_status xray_steer_set_record(const std::string & side);
xray_steer_status xray_steer_reset_all();
