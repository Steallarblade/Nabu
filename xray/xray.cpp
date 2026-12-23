#include "xray.h"

#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
constexpr size_t queue_capacity = 65536;
static_assert((queue_capacity & (queue_capacity - 1)) == 0, "queue capacity must be a power of two");
constexpr size_t event_queue_capacity = 16384;
static_assert((event_queue_capacity & (event_queue_capacity - 1)) == 0, "event queue capacity must be a power of two");
constexpr int32_t max_lens_layers = 6;

struct node_record {
    char name[GGML_MAX_NAME];
    int64_t ne[GGML_MAX_DIMS];
    ggml_type type;
    int32_t n_dims;
};

struct decode_step_context {
    int32_t run_id = -1;
    int32_t slot_id = -1;
    int32_t token_index = 0;
    bool single_token_decode = false;
    std::chrono::steady_clock::time_point last_layer_tp{};
};

struct lens_sample_entry {
    int32_t layer = -1;
    std::vector<float> vec;
};

struct xray_state {
    std::array<node_record, queue_capacity> queue{};
    std::atomic<size_t> head{0};
    std::atomic<size_t> tail{0};
    std::atomic<uint64_t> dropped{0};
    std::atomic<bool> enabled{false};
    std::atomic<bool> started{false};
    std::atomic<bool> capturing{false};
    std::atomic<bool> ended{false};
    std::atomic<bool> stopping{false};
    std::thread writer;

    std::array<xray_event_record, event_queue_capacity> events{};
    std::atomic<size_t> event_head{0};
    std::atomic<size_t> event_tail{0};
    std::atomic<uint64_t> event_seq{0};
    std::atomic<uint64_t> event_dropped{0};
    std::atomic<bool> event_enabled{false};
    std::atomic<bool> event_token_ids{false};
    std::atomic<bool> event_subscriber{false};
    std::atomic<uint8_t> capture_mode{static_cast<uint8_t>(xray_capture_mode::off)};
    std::atomic<bool> matmul_enabled{false};
    std::atomic<bool> attn_residual_enabled{false};
    std::atomic<bool> attn_weights_enabled{false};
    std::atomic<bool> lens_enabled{false};
    std::vector<float> attn_host_buf;

    // Stage E: Non-destructive in-RAM layer gain/mute, single-neuron clamp & full-dim activation steering.
    std::atomic<bool> steer_active{false};
    std::atomic<bool> steer_neurons_active{false};
    std::atomic<int32_t> steer_record_mode{0}; // 0=none, 1=A, 2=B
    std::mutex steer_mutex;
    std::unordered_map<int32_t, float> steer_gains;
    std::unordered_map<int32_t, std::vector<std::pair<int32_t, float>>> steer_neurons;
    std::unordered_map<int32_t, std::vector<double>> steer_sum_a;
    std::unordered_map<int32_t, int32_t> steer_cnt_a;
    std::unordered_map<int32_t, std::vector<double>> steer_sum_b;
    std::unordered_map<int32_t, int32_t> steer_cnt_b;
    std::unordered_map<int32_t, std::vector<float>> steer_dirs;
    float steer_alpha = 0.0f;
    int32_t steer_layer_min = 0;
    int32_t steer_layer_max = 999;
    std::mutex event_wait_mutex;
    std::condition_variable event_cv;

    // Decode step capture state (accessed only on the single eval thread while step_active is true).
    std::atomic<bool> step_active{false};
    decode_step_context step{};
    std::vector<float> host_buf;
    std::vector<float> proj_matrix;
    size_t proj_hidden_size = 0;
    int32_t pending_route_layer = -1;
    int32_t pending_route_count = 0;
    int32_t pending_route_experts[XRAY_ROUTE_MAX_K]{};

    // Dynamically discovered graph capabilities & weight tensor registry (no hardcoding).
    std::atomic<bool> caps_probed{false};
    xray_graph_capabilities probe_work{};
    std::mutex caps_mutex;
    xray_graph_capabilities published_caps{};
    std::unordered_map<std::string, struct ggml_tensor *> weight_tensors;
    struct ggml_tensor * output_weight = nullptr;
    struct ggml_tensor * output_norm_weight = nullptr;
    std::vector<float> output_norm_host;

    // Sampled layer vectors for GPU Logit Lens (computed after llama_synchronize).
    std::vector<lens_sample_entry> lens_samples;
    ggml_backend_t lens_backend = nullptr;
    struct ggml_context * lens_ctx = nullptr;
    ggml_backend_buffer_t lens_buf = nullptr;
    struct ggml_tensor * lens_in = nullptr;
    struct ggml_tensor * lens_out = nullptr;
    struct ggml_cgraph * lens_gf = nullptr;
    int32_t lens_alloc_k = 0;
    int64_t lens_alloc_dim = 0;
    int64_t lens_alloc_vocab = 0;
    std::vector<float> lens_norm_batch;
    std::vector<float> lens_logits_host;
};

xray_state state;

uint64_t now_monotonic_ms() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

bool env_flag_enabled(const char * name, bool default_val = false) {
    const char * val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return default_val;
    }
    return std::strcmp(val, "1") == 0 || std::strcmp(val, "true") == 0 || std::strcmp(val, "on") == 0;
}

bool parse_layer_suffix(const char * name, const char * prefix, int32_t & layer_out) {
    if (name == nullptr) {
        return false;
    }
    const size_t plen = std::strlen(prefix);
    if (std::strncmp(name, prefix, plen) != 0) {
        return false;
    }
    const char * p = name + plen;
    if (*p < '0' || *p > '9') {
        return false;
    }
    int32_t val = 0;
    while (*p >= '0' && *p <= '9') {
        val = val * 10 + (*p - '0');
        ++p;
    }
    if (*p != '\0') {
        return false;
    }
    layer_out = val;
    return true;
}

int32_t parse_blk_layer(const char * weight_name) {
    if (weight_name == nullptr || std::strncmp(weight_name, "blk.", 4) != 0) {
        return -1;
    }
    const char * p = weight_name + 4;
    if (*p < '0' || *p > '9') {
        return -1;
    }
    int32_t val = 0;
    while (*p >= '0' && *p <= '9') {
        val = val * 10 + (*p - '0');
        ++p;
    }
    return (*p == '.') ? val : -1;
}

bool is_lens_probe_layer(int32_t layer_idx, int32_t n_layers) {
    if (n_layers <= 0 || layer_idx < 0) {
        return false;
    }
    if (n_layers <= max_lens_layers) {
        return true;
    }
    const int32_t last = n_layers - 1;
    const int32_t probes[max_lens_layers] = {
        0,
        n_layers / 4,
        n_layers / 2,
        (3 * n_layers) / 4,
        std::max(0, last - 4),
        last,
    };
    for (int32_t p : probes) {
        if (layer_idx == p) {
            return true;
        }
    }
    return false;
}

void publish_capabilities_if_ready() {
    if (state.caps_probed.load(std::memory_order_acquire)) {
        return;
    }
    if (!state.probe_work.has_l_out && !state.probe_work.has_ffn_out) {
        return;
    }
    state.probe_work.probed = true;
    {
        std::lock_guard<std::mutex> lock(state.caps_mutex);
        state.published_caps = state.probe_work;
    }
    state.caps_probed.store(true, std::memory_order_release);
}

void register_weight_tensor(struct ggml_tensor * t) {
    if (t == nullptr || t->name[0] == '\0' || t->buffer == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(state.caps_mutex);
    if (state.weight_tensors.find(t->name) == state.weight_tensors.end()) {
        state.weight_tensors.emplace(t->name, t);
    }
}

void probe_tensor_capabilities(const struct ggml_tensor * tensor) {
    if (tensor == nullptr) {
        return;
    }
    const char * name = tensor->name;
    int32_t layer_idx = -1;
    if (parse_layer_suffix(name, "l_out-", layer_idx)) {
        state.probe_work.has_l_out = true;
        if (layer_idx + 1 > state.probe_work.n_layers) {
            state.probe_work.n_layers = layer_idx + 1;
        }
        if (tensor->ne[0] > 0) {
            state.probe_work.hidden_size = static_cast<int32_t>(tensor->ne[0]);
        }
    } else if (parse_layer_suffix(name, "attn_residual-", layer_idx)) {
        state.probe_work.has_attn_residual = true;
    } else if (parse_layer_suffix(name, "ffn_out-", layer_idx)) {
        state.probe_work.has_ffn_out = true;
        if (!state.probe_work.has_l_out) {
            if (layer_idx + 1 > state.probe_work.n_layers) {
                state.probe_work.n_layers = layer_idx + 1;
            }
            if (tensor->ne[0] > 0) {
                state.probe_work.hidden_size = static_cast<int32_t>(tensor->ne[0]);
            }
        }
    } else if (std::strcmp(name, "result_norm") == 0) {
        state.probe_work.has_result_norm = true;
        for (int i = 0; i < 2; ++i) {
            if (tensor->src[i] != nullptr && std::strstr(tensor->src[i]->name, "output_norm") != nullptr) {
                state.output_norm_weight = tensor->src[i];
                register_weight_tensor(tensor->src[i]);
            }
        }
        if (state.output_norm_weight == nullptr && tensor->op == GGML_OP_MUL && tensor->src[1] != nullptr) {
            state.output_norm_weight = tensor->src[1];
            register_weight_tensor(tensor->src[1]);
        }
    } else if (std::strcmp(name, "result_output") == 0) {
        state.probe_work.has_result_output = true;
        if (tensor->src[0] != nullptr) {
            state.output_weight = tensor->src[0];
            register_weight_tensor(tensor->src[0]);
        }
        publish_capabilities_if_ready();
    }

    if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
        if (tensor->src[0] != nullptr && tensor->src[0]->name[0] != '\0') {
            state.probe_work.has_matmul_weights = true;
            register_weight_tensor(tensor->src[0]);
        }
        if (tensor->op == GGML_OP_MUL_MAT_ID) {
            state.probe_work.has_moe_route = true;
        }
    }
    if (std::strstr(name, "ffn_moe_") != nullptr) {
        state.probe_work.has_moe_route = true;
        int32_t moe_l = -1;
        if (parse_layer_suffix(name, "ffn_moe_probs-", moe_l) && tensor->ne[0] > state.probe_work.n_experts) {
            state.probe_work.n_experts = static_cast<int32_t>(tensor->ne[0]);
        } else if (parse_layer_suffix(name, "ffn_moe_topk-", moe_l) && tensor->ne[0] > state.probe_work.n_experts_used) {
            state.probe_work.n_experts_used = static_cast<int32_t>(tensor->ne[0]);
        }
    }
}

void ensure_projection_matrix(size_t hidden_size) {
    if (state.proj_hidden_size == hidden_size && !state.proj_matrix.empty()) {
        return;
    }
    state.proj_matrix.resize(static_cast<size_t>(XRAY_VEC_SAMPLE_DIM) * hidden_size);
    // Fixed deterministic seed per session so vec_sample coordinates stay comparable across runs and topic landmarks.
    const uint64_t seed = 0x5852415950524F4AULL;
    std::mt19937_64 rng(seed);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(hidden_size));
    std::normal_distribution<float> dist(0.0f, inv_sqrt_d);
    for (float & v : state.proj_matrix) {
        v = dist(rng);
    }
    state.proj_hidden_size = hidden_size;
}

void free_lens_resources() {
    if (state.lens_buf != nullptr) {
        ggml_backend_buffer_free(state.lens_buf);
        state.lens_buf = nullptr;
    }
    if (state.lens_ctx != nullptr) {
        ggml_free(state.lens_ctx);
        state.lens_ctx = nullptr;
    }
    if (state.lens_backend != nullptr) {
        ggml_backend_free(state.lens_backend);
        state.lens_backend = nullptr;
    }
    state.lens_in = nullptr;
    state.lens_out = nullptr;
    state.lens_gf = nullptr;
    state.lens_alloc_k = 0;
}

bool ensure_lens_graph(struct ggml_tensor * output_weight, int32_t k) {
    if (output_weight == nullptr || output_weight->buffer == nullptr || k <= 0) {
        return false;
    }
    const int64_t dim = output_weight->ne[0];
    const int64_t vocab = output_weight->ne[1];
    if (state.lens_backend != nullptr && state.lens_gf != nullptr &&
        state.lens_alloc_k == k && state.lens_alloc_dim == dim && state.lens_alloc_vocab == vocab) {
        return true;
    }

    if (state.lens_buf != nullptr) {
        ggml_backend_buffer_free(state.lens_buf);
        state.lens_buf = nullptr;
    }
    if (state.lens_ctx != nullptr) {
        ggml_free(state.lens_ctx);
        state.lens_ctx = nullptr;
    }

    if (state.lens_backend == nullptr) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(output_weight->buffer);
        ggml_backend_dev_t dev = buft != nullptr ? ggml_backend_buft_get_device(buft) : nullptr;
        if (dev != nullptr) {
            state.lens_backend = ggml_backend_dev_init(dev, nullptr);
        }
        if (state.lens_backend == nullptr) {
            return false;
        }
    }

    const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false);
    struct ggml_init_params params = { ctx_size, nullptr, true };
    state.lens_ctx = ggml_init(params);
    if (state.lens_ctx == nullptr) {
        return false;
    }

    state.lens_in = ggml_new_tensor_2d(state.lens_ctx, GGML_TYPE_F32, dim, k);
    state.lens_out = ggml_mul_mat(state.lens_ctx, output_weight, state.lens_in);
    state.lens_gf = ggml_new_graph_custom(state.lens_ctx, 16, false);
    ggml_build_forward_expand(state.lens_gf, state.lens_out);

    state.lens_buf = ggml_backend_alloc_ctx_tensors(state.lens_ctx, state.lens_backend);
    if (state.lens_buf == nullptr) {
        ggml_free(state.lens_ctx);
        state.lens_ctx = nullptr;
        state.lens_in = nullptr;
        state.lens_out = nullptr;
        state.lens_gf = nullptr;
        return false;
    }

    state.lens_alloc_k = k;
    state.lens_alloc_dim = dim;
    state.lens_alloc_vocab = vocab;
    return true;
}

void writer_loop() {
    std::unordered_set<std::string> seen;
    for (;;) {
        bool did_work = false;
        size_t tail = state.tail.load(std::memory_order_relaxed);
        const size_t head = state.head.load(std::memory_order_acquire);
        while (tail != head) {
            const node_record & record = state.queue[tail & (queue_capacity - 1)];
            if (seen.emplace(record.name).second) {
                std::printf("[XRAY_DUMP_NAMES] node=%s shape=[", record.name);
                for (int32_t i = 0; i < record.n_dims; ++i) {
                    std::printf("%s%lld", i == 0 ? "" : ",", static_cast<long long>(record.ne[i]));
                }
                std::printf("] type=%s\n", ggml_type_name(record.type));
                std::fflush(stdout);
            }
            ++tail;
            state.tail.store(tail, std::memory_order_release);
            did_work = true;
        }

        if (state.ended.load(std::memory_order_acquire) && tail == state.head.load(std::memory_order_acquire)) {
            const uint64_t dropped = state.dropped.load(std::memory_order_relaxed);
            std::printf("[XRAY_DUMP_NAMES] capture complete: %zu unique nodes", seen.size());
            if (dropped != 0) {
                std::printf("; dropped %llu metadata records because the bounded queue filled",
                    static_cast<unsigned long long>(dropped));
            }
            std::printf("\n");
            std::fflush(stdout);
            return;
        }
        if (state.stopping.load(std::memory_order_relaxed)) {
            return;
        }
        if (!did_work) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
}

void enqueue_event(xray_event_record record) {
    if (!state.event_enabled.load(std::memory_order_acquire) ||
        !state.event_subscriber.load(std::memory_order_acquire)) {
        return;
    }
    const size_t head = state.event_head.load(std::memory_order_relaxed);
    const size_t tail = state.event_tail.load(std::memory_order_acquire);
    if (head - tail >= event_queue_capacity) {
        state.event_dropped.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(state.event_wait_mutex);
        }
        state.event_cv.notify_one();
        return;
    }

    record.seq = state.event_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    record.timestamp_ms = now_monotonic_ms();
    state.events[head & (event_queue_capacity - 1)] = record;
    state.event_head.store(head + 1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(state.event_wait_mutex);
    }
    state.event_cv.notify_one();
}

xray_event_record make_event(xray_event_type type, int32_t run_id, int32_t slot_id) {
    xray_event_record event{};
    event.type = type;
    event.run_id = run_id;
    event.slot_id = slot_id;
    return event;
}

bool is_single_token_f32_vector(const struct ggml_tensor * tensor) {
    return tensor != nullptr &&
        tensor->type == GGML_TYPE_F32 &&
        tensor->ne[0] > 0 &&
        tensor->ne[1] == 1 &&
        tensor->ne[2] == 1 &&
        tensor->ne[3] == 1;
}
} // namespace

void xray_initialize() {
    state.event_enabled.store(env_flag_enabled("XRAY_EVENTS"), std::memory_order_release);
    state.event_token_ids.store(
        state.event_enabled.load(std::memory_order_acquire) && env_flag_enabled("XRAY_EVENTS_TOKEN_IDS"),
        std::memory_order_release);

    xray_capture_mode mode = xray_capture_mode::off;
    const char * capture_value = std::getenv("XRAY_CAPTURE");
    if (capture_value != nullptr) {
        if (std::strcmp(capture_value, "light") == 0) {
            mode = xray_capture_mode::light;
        } else if (std::strcmp(capture_value, "full") == 0) {
            mode = xray_capture_mode::full;
        }
    }
    state.capture_mode.store(static_cast<uint8_t>(mode), std::memory_order_release);

    // Performance-pass opt-in flags for Full mode (default off so Full runs much faster unless needed).
    state.matmul_enabled.store(mode == xray_capture_mode::full && env_flag_enabled("XRAY_MATMUL", false), std::memory_order_release);
    state.attn_residual_enabled.store(mode == xray_capture_mode::full && env_flag_enabled("XRAY_ATTN_RESIDUAL", false), std::memory_order_release);
    state.attn_weights_enabled.store(mode != xray_capture_mode::off && env_flag_enabled("XRAY_ATTN_WEIGHTS", false), std::memory_order_release);
    state.lens_enabled.store(mode == xray_capture_mode::full && env_flag_enabled("XRAY_LENS", false), std::memory_order_release);

    if (!env_flag_enabled("XRAY_DUMP_NAMES")) {
        return;
    }
    state.enabled.store(true, std::memory_order_release);
    std::printf("[XRAY_DUMP_NAMES] enabled; waiting for one generated-token decode step\n");
    std::fflush(stdout);
    state.writer = std::thread(writer_loop);
}

void * xray_callback_user_data() {
    return &state;
}

bool xray_names_pending() {
    return state.enabled.load(std::memory_order_acquire) && !state.started.load(std::memory_order_acquire);
}

void xray_begin_decode_step(int32_t run_id, int32_t slot_id, int32_t token_index, bool single_token_decode) {
    bool expected = false;
    if (state.enabled.load(std::memory_order_acquire) &&
        state.started.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        state.capturing.store(true, std::memory_order_release);
    }

    state.step.run_id = run_id;
    state.step.slot_id = slot_id;
    state.step.token_index = token_index;
    state.step.single_token_decode = single_token_decode;
    state.step.last_layer_tp = std::chrono::steady_clock::now();
    state.lens_samples.clear();
    state.pending_route_layer = -1;
    state.pending_route_count = 0;
    state.step_active.store(true, std::memory_order_release);
}

void xray_end_decode_step() {
    state.step_active.store(false, std::memory_order_release);
    publish_capabilities_if_ready();
    if (state.started.load(std::memory_order_acquire)) {
        state.capturing.store(false, std::memory_order_release);
        state.ended.store(true, std::memory_order_release);
    }
}

bool xray_eval_callback(struct ggml_tensor * tensor, bool ask, void * user_data) {
    (void) user_data;
    const auto mode = static_cast<xray_capture_mode>(state.capture_mode.load(std::memory_order_acquire));

    if (ask) {
        if (!state.caps_probed.load(std::memory_order_acquire)) {
            probe_tensor_capabilities(tensor);
        }

        if (state.capturing.load(std::memory_order_acquire)) {
            const size_t head = state.head.load(std::memory_order_relaxed);
            const size_t tail = state.tail.load(std::memory_order_acquire);
            if (head - tail >= queue_capacity) {
                state.dropped.fetch_add(1, std::memory_order_relaxed);
            } else {
                node_record & record = state.queue[head & (queue_capacity - 1)];
                std::memcpy(record.name, tensor->name, sizeof(record.name));
                record.name[sizeof(record.name) - 1] = '\0';
                std::memcpy(record.ne, tensor->ne, sizeof(record.ne));
                record.type = tensor->type;
                record.n_dims = ggml_n_dims(tensor);
                state.head.store(head + 1, std::memory_order_release);
            }
        }

        if (mode == xray_capture_mode::off ||
            !state.step_active.load(std::memory_order_acquire) ||
            !state.step.single_token_decode ||
            !state.event_enabled.load(std::memory_order_acquire) ||
            !state.event_subscriber.load(std::memory_order_acquire)) {
            return false;
        }

        // Optional matmul events by weight source name only (zero data copy).
        if (state.matmul_enabled.load(std::memory_order_acquire) &&
            (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) &&
            tensor->src[0] != nullptr && tensor->src[0]->name[0] != '\0') {
            auto ev = make_event(xray_event_type::matmul, state.step.run_id, state.step.slot_id);
            ev.token_index = state.step.token_index;
            ev.layer_index = parse_blk_layer(tensor->src[0]->name);
            std::strncpy(ev.tensor_name, tensor->src[0]->name, sizeof(ev.tensor_name) - 1);
            std::strncpy(ev.node_kind, tensor->name, sizeof(ev.node_kind) - 1);
            enqueue_event(ev);
        }

        // MoE routing nodes (tiny top-k ids & weights; zero cost on dense models).
        // Note: ffn_moe_topk is [k, 1] I32; ffn_moe_weights is [1, k, 1] or [k, 1, 1] F32.
        if (state.probe_work.has_moe_route) {
            int32_t moe_layer = -1;
            const int64_t nelem = ggml_nelements(tensor);
            if (tensor->type == GGML_TYPE_I32 && nelem > 0 && nelem <= XRAY_ROUTE_MAX_K &&
                tensor->ne[2] == 1 && tensor->ne[3] == 1 && parse_layer_suffix(tensor->name, "ffn_moe_topk-", moe_layer)) {
                return true;
            }
            if (tensor->type == GGML_TYPE_F32 && nelem > 0 && nelem <= XRAY_ROUTE_MAX_K &&
                tensor->ne[2] == 1 && tensor->ne[3] == 1 && parse_layer_suffix(tensor->name, "ffn_moe_weights-", moe_layer)) {
                return true;
            }
        }

        // Opt-in Attention Spotlight: tap kq_soft_max-N when --flash-attn off (capped at 2048 KV positions).
        if (state.attn_weights_enabled.load(std::memory_order_acquire) &&
            tensor->type == GGML_TYPE_F32 &&
            tensor->ne[1] == 1 && tensor->ne[3] == 1 &&
            tensor->ne[0] > 0 && tensor->ne[0] <= 2048 &&
            tensor->ne[2] > 0 && tensor->ne[2] <= 256) {
            int32_t attn_layer = -1;
            if (parse_layer_suffix(tensor->name, "kq_soft_max-", attn_layer)) {
                return true;
            }
        }

        if (!is_single_token_f32_vector(tensor)) {
            return false;
        }

        int32_t layer_idx = -1;
        if (parse_layer_suffix(tensor->name, "l_out-", layer_idx)) {
            return true;
        }
        // Fallback for architectures without l_out-N (e.g., Qwen4 Hyper-Connections which emit ffn_out-N).
        if (!state.probe_work.has_l_out && parse_layer_suffix(tensor->name, "ffn_out-", layer_idx)) {
            return true;
        }
        if (state.attn_residual_enabled.load(std::memory_order_acquire) &&
            parse_layer_suffix(tensor->name, "attn_residual-", layer_idx)) {
            return true;
        }
        if (state.steer_neurons_active.load(std::memory_order_acquire) &&
            (parse_layer_suffix(tensor->name, "ffn_swiglu-", layer_idx) ||
             parse_layer_suffix(tensor->name, "ffn_gate_par-", layer_idx))) {
            return true;
        }
        return false;
    }

    // Data phase (ask == false): always return true so ggml continues graph execution.
    if (mode == xray_capture_mode::off ||
        !state.step_active.load(std::memory_order_acquire) ||
        !state.step.single_token_decode) {
        return true;
    }

    // Handle MoE router top-k expert IDs & weights (only ~32 bytes copied).
    if (state.probe_work.has_moe_route) {
        int32_t moe_layer = -1;
        const int64_t nelem = ggml_nelements(tensor);
        if (tensor->type == GGML_TYPE_I32 && nelem > 0 && nelem <= XRAY_ROUTE_MAX_K &&
            parse_layer_suffix(tensor->name, "ffn_moe_topk-", moe_layer)) {
            const int32_t k = static_cast<int32_t>(nelem);
            ggml_backend_tensor_get(tensor, state.pending_route_experts, 0, static_cast<size_t>(k) * sizeof(int32_t));
            state.pending_route_layer = moe_layer;
            state.pending_route_count = k;
            return true;
        }
        if (tensor->type == GGML_TYPE_F32 && nelem > 0 && nelem <= XRAY_ROUTE_MAX_K &&
            parse_layer_suffix(tensor->name, "ffn_moe_weights-", moe_layer)) {
            if (state.pending_route_layer == moe_layer && state.pending_route_count > 0) {
                const int32_t k = std::min(state.pending_route_count, static_cast<int32_t>(nelem));
                float w[XRAY_ROUTE_MAX_K]{};
                ggml_backend_tensor_get(tensor, w, 0, static_cast<size_t>(k) * sizeof(float));
                auto rev = make_event(xray_event_type::route, state.step.run_id, state.step.slot_id);
                rev.token_index = state.step.token_index;
                rev.layer_index = moe_layer;
                rev.route_count = k;
                for (int32_t i = 0; i < k; ++i) {
                    rev.route_experts[i] = state.pending_route_experts[i];
                    rev.route_weights[i] = w[i];
                }
                enqueue_event(rev);
                state.pending_route_layer = -1;
                state.pending_route_count = 0;
            }
            return true;
        }
    }

    // Opt-in Attention Spotlight: average head weights on kq_soft_max-N and emit top-16 KV positions.
    if (state.attn_weights_enabled.load(std::memory_order_acquire) &&
        tensor->type == GGML_TYPE_F32 &&
        tensor->ne[1] == 1 && tensor->ne[3] == 1 &&
        tensor->ne[0] > 0 && tensor->ne[0] <= 2048 &&
        tensor->ne[2] > 0 && tensor->ne[2] <= 256) {
        int32_t attn_layer = -1;
        if (parse_layer_suffix(tensor->name, "kq_soft_max-", attn_layer)) {
            const int64_t n_kv = tensor->ne[0];
            const int64_t n_head = tensor->ne[2];
            const size_t total = static_cast<size_t>(n_kv * n_head);
            state.attn_host_buf.resize(total);
            ggml_backend_tensor_get(tensor, state.attn_host_buf.data(), 0, total * sizeof(float));

            std::array<std::pair<float, int32_t>, XRAY_ATTN_TOP_K> best;
            for (auto & b : best) {
                b = { -1.0f, -1 };
            }
            const float inv_heads = 1.0f / static_cast<float>(n_head);
            for (int64_t k = 0; k < n_kv; ++k) {
                float sum = 0.0f;
                for (int64_t h = 0; h < n_head; ++h) {
                    const float v = state.attn_host_buf[static_cast<size_t>(h * n_kv + k)];
                    if (std::isfinite(v) && v > 0.0f) {
                        sum += v;
                    }
                }
                const float avg = sum * inv_heads;
                if (avg > best[XRAY_ATTN_TOP_K - 1].first) {
                    best[XRAY_ATTN_TOP_K - 1] = { avg, static_cast<int32_t>(k) };
                    for (int j = XRAY_ATTN_TOP_K - 1; j > 0 && best[j].first > best[j - 1].first; --j) {
                        std::swap(best[j], best[j - 1]);
                    }
                }
            }
            auto aev = make_event(xray_event_type::attn, state.step.run_id, state.step.slot_id);
            aev.token_index = state.step.token_index;
            aev.layer_index = attn_layer;
            aev.attn_kv_len = static_cast<int32_t>(n_kv);
            aev.attn_count = 0;
            for (int j = 0; j < XRAY_ATTN_TOP_K; ++j) {
                if (best[j].second < 0 || best[j].first <= 0.0f) {
                    continue;
                }
                aev.attn_pos[aev.attn_count] = best[j].second;
                aev.attn_weights[aev.attn_count] = best[j].first;
                aev.attn_count++;
            }
            if (aev.attn_count > 0) {
                enqueue_event(aev);
            }
            return true;
        }
    }

    if (!is_single_token_f32_vector(tensor)) {
        return true;
    }

    int32_t layer_idx = -1;
    // Stage E: Single-neuron MLP boost/clamp on intermediate SwiGLU activation (4 bytes per neuron).
    if (state.steer_neurons_active.load(std::memory_order_acquire) &&
        (parse_layer_suffix(tensor->name, "ffn_swiglu-", layer_idx) ||
         parse_layer_suffix(tensor->name, "ffn_gate_par-", layer_idx))) {
        std::vector<std::pair<int32_t, float>> targets;
        {
            std::lock_guard<std::mutex> lock(state.steer_mutex);
            auto it = state.steer_neurons.find(layer_idx);
            if (it != state.steer_neurons.end()) {
                targets = it->second;
            }
        }
        for (const auto & item : targets) {
            const int32_t idx = item.first;
            const float delta = item.second;
            if (idx >= 0 && static_cast<int64_t>(idx) < tensor->ne[0]) {
                float val = 0.0f;
                const size_t byte_off = static_cast<size_t>(idx) * sizeof(float);
                ggml_backend_tensor_get(tensor, &val, byte_off, sizeof(float));
                val += delta;
                ggml_backend_tensor_set(tensor, &val, byte_off, sizeof(float));
            }
        }
        return true;
    }

    const char * kind = nullptr;
    bool is_l_out = false;
    if (parse_layer_suffix(tensor->name, "l_out-", layer_idx)) {
        kind = "l_out";
        is_l_out = true;
    } else if (!state.probe_work.has_l_out && parse_layer_suffix(tensor->name, "ffn_out-", layer_idx)) {
        kind = "l_out";
        is_l_out = true;
    } else if (state.attn_residual_enabled.load(std::memory_order_acquire) &&
               parse_layer_suffix(tensor->name, "attn_residual-", layer_idx)) {
        kind = "attn_residual";
    } else {
        return true;
    }

    const size_t n = static_cast<size_t>(tensor->ne[0]);
    if (state.host_buf.size() < n) {
        state.host_buf.resize(n);
    }
    ggml_backend_tensor_get(tensor, state.host_buf.data(), 0, n * sizeof(float));

    // Stage E: Record full-dim Contrast Probe vectors or apply non-destructive in-RAM gain/steering.
    if (is_l_out && layer_idx >= 0) {
        const int32_t rec_mode = state.steer_record_mode.load(std::memory_order_acquire);
        if (rec_mode == 1 || rec_mode == 2) {
            std::lock_guard<std::mutex> lock(state.steer_mutex);
            auto & sums = (rec_mode == 1) ? state.steer_sum_a : state.steer_sum_b;
            auto & cnts = (rec_mode == 1) ? state.steer_cnt_a : state.steer_cnt_b;
            auto & acc = sums[layer_idx];
            if (acc.size() != n) {
                acc.assign(n, 0.0);
                cnts[layer_idx] = 0;
            }
            for (size_t i = 0; i < n; ++i) {
                acc[i] += static_cast<double>(state.host_buf[i]);
            }
            cnts[layer_idx] += 1;
        }
        if (state.steer_active.load(std::memory_order_acquire)) {
            bool modified = false;
            {
                std::lock_guard<std::mutex> lock(state.steer_mutex);
                float gain = 1.0f;
                auto git = state.steer_gains.find(layer_idx);
                if (git != state.steer_gains.end()) {
                    gain = git->second;
                }
                const float alpha = (layer_idx >= state.steer_layer_min && layer_idx <= state.steer_layer_max) ? state.steer_alpha : 0.0f;
                const std::vector<float> * dir = nullptr;
                if (std::fabs(alpha) > 1e-6f) {
                    auto dit = state.steer_dirs.find(layer_idx);
                    if (dit != state.steer_dirs.end() && dit->second.size() == n) {
                        dir = &dit->second;
                    }
                }
                if (std::fabs(gain - 1.0f) > 1e-5f || dir != nullptr) {
                    if (dir != nullptr) {
                        const float * dv = dir->data();
                        for (size_t i = 0; i < n; ++i) {
                            state.host_buf[i] = state.host_buf[i] * gain + alpha * dv[i];
                        }
                    } else {
                        for (size_t i = 0; i < n; ++i) {
                            state.host_buf[i] *= gain;
                        }
                    }
                    modified = true;
                }
            }
            if (modified) {
                ggml_backend_tensor_set(tensor, state.host_buf.data(), 0, n * sizeof(float));
            }
        }
    }

    double sum = 0.0;
    double sum_sq = 0.0;
    float max_abs = 0.0f;
    const float * data = state.host_buf.data();
    for (size_t i = 0; i < n; ++i) {
        const float v = data[i];
        const double dv = static_cast<double>(v);
        sum += dv;
        sum_sq += dv * dv;
        const float av = std::fabs(v);
        if (av > max_abs) {
            max_abs = av;
        }
    }

    const double mean = sum / static_cast<double>(n);
    const double var = std::max(0.0, (sum_sq / static_cast<double>(n)) - mean * mean);
    const auto now = std::chrono::steady_clock::now();
    const float ms = static_cast<float>(std::chrono::duration<double, std::milli>(now - state.step.last_layer_tp).count());
    state.step.last_layer_tp = now;

    auto layer_ev = make_event(xray_event_type::layer, state.step.run_id, state.step.slot_id);
    layer_ev.token_index = state.step.token_index;
    layer_ev.layer_index = layer_idx;
    layer_ev.norm = static_cast<float>(std::sqrt(sum_sq));
    layer_ev.mean = static_cast<float>(mean);
    layer_ev.std_dev = static_cast<float>(std::sqrt(var));
    layer_ev.max_abs = max_abs;
    layer_ev.duration_ms = ms;
    std::strncpy(layer_ev.node_kind, kind, sizeof(layer_ev.node_kind) - 1);
    enqueue_event(layer_ev);

    if (mode == xray_capture_mode::full) {
        ensure_projection_matrix(n);
        auto vec_ev = make_event(xray_event_type::vec_sample, state.step.run_id, state.step.slot_id);
        vec_ev.token_index = state.step.token_index;
        vec_ev.layer_index = layer_idx;
        std::strncpy(vec_ev.node_kind, kind, sizeof(vec_ev.node_kind) - 1);
        for (int32_t r = 0; r < XRAY_VEC_SAMPLE_DIM; ++r) {
            const float * row = state.proj_matrix.data() + static_cast<size_t>(r) * n;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            size_t j = 0;
            for (; j + 3 < n; j += 4) {
                a0 += row[j] * data[j];
                a1 += row[j + 1] * data[j + 1];
                a2 += row[j + 2] * data[j + 2];
                a3 += row[j + 3] * data[j + 3];
            }
            float acc = (a0 + a1) + (a2 + a3);
            for (; j < n; ++j) {
                acc += row[j] * data[j];
            }
            vec_ev.vec_sample[r] = acc;
        }
        enqueue_event(vec_ev);

        if (is_l_out && state.lens_enabled.load(std::memory_order_acquire) &&
            is_lens_probe_layer(layer_idx, state.probe_work.n_layers) &&
            static_cast<int32_t>(state.lens_samples.size()) < max_lens_layers) {
            lens_sample_entry entry;
            entry.layer = layer_idx;
            entry.vec.assign(data, data + n);
            state.lens_samples.push_back(std::move(entry));
        }
    }

    return true;
}

std::vector<xray_lens_layer_result> xray_compute_logit_lens() {
    std::vector<xray_lens_layer_result> out;
    if (!state.lens_enabled.load(std::memory_order_acquire) ||
        !state.event_subscriber.load(std::memory_order_acquire) ||
        state.lens_samples.empty() ||
        state.output_weight == nullptr) {
        return out;
    }

    const int32_t k = static_cast<int32_t>(state.lens_samples.size());
    const int64_t dim = state.output_weight->ne[0];
    const int64_t vocab = state.output_weight->ne[1];
    if (dim <= 0 || vocab <= 0) {
        return out;
    }

    // Lazily copy output_norm.weight once to host (20 KB).
    if (state.output_norm_host.empty() && state.output_norm_weight != nullptr && state.output_norm_weight->ne[0] == dim) {
        state.output_norm_host.resize(static_cast<size_t>(dim));
        if (state.output_norm_weight->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(state.output_norm_weight, state.output_norm_host.data(), 0, static_cast<size_t>(dim) * sizeof(float));
        } else {
            const auto * traits = ggml_get_type_traits(state.output_norm_weight->type);
            if (traits != nullptr && traits->to_float != nullptr) {
                std::vector<uint8_t> raw(ggml_nbytes(state.output_norm_weight));
                ggml_backend_tensor_get(state.output_norm_weight, raw.data(), 0, raw.size());
                traits->to_float(raw.data(), state.output_norm_host.data(), dim);
            } else {
                state.output_norm_host.assign(static_cast<size_t>(dim), 1.0f);
            }
        }
    }

    if (!ensure_lens_graph(state.output_weight, k)) {
        return out;
    }

    state.lens_norm_batch.resize(static_cast<size_t>(dim) * static_cast<size_t>(k));
    const float eps = 1e-6f;
    for (int32_t s = 0; s < k; ++s) {
        const auto & src = state.lens_samples[s].vec;
        if (static_cast<int64_t>(src.size()) != dim) {
            continue;
        }
        double sum_sq = 0.0;
        for (int64_t i = 0; i < dim; ++i) {
            const double v = static_cast<double>(src[i]);
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
        float * dst = state.lens_norm_batch.data() + static_cast<size_t>(s) * static_cast<size_t>(dim);
        if (!state.output_norm_host.empty()) {
            for (int64_t i = 0; i < dim; ++i) {
                dst[i] = src[i] * inv_rms * state.output_norm_host[i];
            }
        } else {
            for (int64_t i = 0; i < dim; ++i) {
                dst[i] = src[i] * inv_rms;
            }
        }
    }

    ggml_backend_tensor_set(state.lens_in, state.lens_norm_batch.data(), 0, state.lens_norm_batch.size() * sizeof(float));
    if (ggml_backend_graph_compute(state.lens_backend, state.lens_gf) != GGML_STATUS_SUCCESS) {
        return out;
    }

    state.lens_logits_host.resize(static_cast<size_t>(vocab) * static_cast<size_t>(k));
    ggml_backend_tensor_get(state.lens_out, state.lens_logits_host.data(), 0, state.lens_logits_host.size() * sizeof(float));

    out.reserve(k);
    for (int32_t s = 0; s < k; ++s) {
        const float * logits = state.lens_logits_host.data() + static_cast<size_t>(s) * static_cast<size_t>(vocab);
        std::array<std::pair<float, int32_t>, XRAY_LENS_TOP_K> best;
        for (auto & b : best) {
            b = { -1e30f, -1 };
        }
        float max_logit = -1e30f;
        for (int64_t v = 0; v < vocab; ++v) {
            const float val = logits[v];
            if (val > max_logit) {
                max_logit = val;
            }
            if (val > best[XRAY_LENS_TOP_K - 1].first) {
                best[XRAY_LENS_TOP_K - 1] = { val, static_cast<int32_t>(v) };
                for (int j = XRAY_LENS_TOP_K - 1; j > 0 && best[j].first > best[j - 1].first; --j) {
                    std::swap(best[j], best[j - 1]);
                }
            }
        }
        double denom = 0.0;
        for (int64_t v = 0; v < vocab; ++v) {
            denom += std::exp(static_cast<double>(logits[v] - max_logit));
        }
        xray_lens_layer_result res{};
        res.layer = state.lens_samples[s].layer;
        res.count = 0;
        for (int j = 0; j < XRAY_LENS_TOP_K; ++j) {
            if (best[j].second < 0) {
                continue;
            }
            res.top[res.count].token_id = best[j].second;
            res.top[res.count].prob = denom > 0.0 ? static_cast<float>(std::exp(static_cast<double>(best[j].first - max_logit)) / denom) : 0.0f;
            res.top[res.count].token_text[0] = '\0';
            res.count++;
        }
        out.push_back(res);
    }
    return out;
}

xray_weight_heatmap xray_get_weight_heatmap(const std::string & tensor_name, int32_t max_size) {
    xray_weight_heatmap out;
    out.name = tensor_name;
    struct ggml_tensor * t = nullptr;
    {
        std::lock_guard<std::mutex> lock(state.caps_mutex);
        auto it = state.weight_tensors.find(tensor_name);
        if (it != state.weight_tensors.end()) {
            t = it->second;
        }
    }
    if (t == nullptr || t->buffer == nullptr) {
        out.error = "Weight tensor not found in active compute graph: " + tensor_name;
        return out;
    }

    const int32_t grid = std::max(8, std::min(128, max_size));
    const int64_t n_cols = t->ne[0];
    const int64_t n_rows = std::max<int64_t>(1, t->ne[1]);
    if (n_cols <= 0) {
        out.error = "Invalid tensor dimensions.";
        return out;
    }

    const auto * traits = ggml_get_type_traits(t->type);
    if (t->type != GGML_TYPE_F32 && (traits == nullptr || traits->to_float == nullptr)) {
        out.error = std::string("Dequantization to f32 is unsupported for dtype ") + ggml_type_name(t->type);
        return out;
    }

    const int32_t out_rows = static_cast<int32_t>(std::min<int64_t>(n_rows, grid));
    const int32_t out_cols = static_cast<int32_t>(std::min<int64_t>(n_cols, grid));
    const size_t row_bytes = ggml_row_size(t->type, n_cols);
    std::vector<uint8_t> raw_row(row_bytes);
    std::vector<float> f32_row(static_cast<size_t>(n_cols));

    out.dtype = ggml_type_name(t->type);
    out.dim0 = n_cols;
    out.dim1 = n_rows;
    out.rows = out_rows;
    out.cols = out_cols;
    out.values.resize(static_cast<size_t>(out_rows) * static_cast<size_t>(out_cols));

    float min_v = 1e30f;
    float max_v = -1e30f;
    for (int32_t r = 0; r < out_rows; ++r) {
        const int64_t src_row = (static_cast<int64_t>(r) * n_rows) / out_rows;
        const size_t offset = static_cast<size_t>(src_row) * t->nb[1];
        ggml_backend_tensor_get(t, raw_row.data(), offset, row_bytes);
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(f32_row.data(), raw_row.data(), static_cast<size_t>(n_cols) * sizeof(float));
        } else {
            traits->to_float(raw_row.data(), f32_row.data(), n_cols);
        }
        for (int32_t c = 0; c < out_cols; ++c) {
            const int64_t c0 = (static_cast<int64_t>(c) * n_cols) / out_cols;
            const int64_t c1 = std::max(c0 + 1, (static_cast<int64_t>(c + 1) * n_cols) / out_cols);
            double acc = 0.0;
            for (int64_t j = c0; j < c1; ++j) {
                acc += static_cast<double>(f32_row[j]);
            }
            const float avg = static_cast<float>(acc / static_cast<double>(c1 - c0));
            out.values[static_cast<size_t>(r) * static_cast<size_t>(out_cols) + static_cast<size_t>(c)] = avg;
            if (avg < min_v) min_v = avg;
            if (avg > max_v) max_v = avg;
        }
    }
    out.min_val = min_v;
    out.max_val = max_v;
    out.ok = true;
    return out;
}

bool xray_event_stream_enabled() {
    return state.event_enabled.load(std::memory_order_acquire);
}

bool xray_event_token_ids_enabled() {
    return state.event_token_ids.load(std::memory_order_acquire);
}

bool xray_matmul_enabled() {
    return state.matmul_enabled.load(std::memory_order_acquire);
}

bool xray_attn_residual_enabled() {
    return state.attn_residual_enabled.load(std::memory_order_acquire);
}

bool xray_attn_weights_enabled() {
    return state.attn_weights_enabled.load(std::memory_order_acquire);
}

bool xray_lens_enabled() {
    return state.lens_enabled.load(std::memory_order_acquire);
}

xray_capture_mode xray_get_capture_mode() {
    return static_cast<xray_capture_mode>(state.capture_mode.load(std::memory_order_acquire));
}

const char * xray_capture_mode_name(xray_capture_mode mode) {
    switch (mode) {
        case xray_capture_mode::light: return "light";
        case xray_capture_mode::full:  return "full";
        case xray_capture_mode::off:
        default:                       return "off";
    }
}

xray_graph_capabilities xray_get_graph_capabilities() {
    std::lock_guard<std::mutex> lock(state.caps_mutex);
    return state.published_caps;
}

bool xray_event_stream_claim() {
    bool expected = false;
    if (!state.event_enabled.load(std::memory_order_acquire) ||
        !state.event_subscriber.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return false;
    }
    state.event_tail.store(state.event_head.load(std::memory_order_acquire), std::memory_order_release);
    return true;
}

void xray_event_stream_release() {
    state.event_subscriber.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(state.event_wait_mutex);
    }
    state.event_cv.notify_one();
}

bool xray_event_pop(xray_event_record & event) {
    const size_t tail = state.event_tail.load(std::memory_order_relaxed);
    const size_t head = state.event_head.load(std::memory_order_acquire);
    if (tail == head) {
        return false;
    }
    event = state.events[tail & (event_queue_capacity - 1)];
    state.event_tail.store(tail + 1, std::memory_order_release);
    return true;
}

bool xray_event_wait(uint32_t timeout_ms) {
    if (state.event_tail.load(std::memory_order_relaxed) != state.event_head.load(std::memory_order_acquire)) {
        return true;
    }
    std::unique_lock<std::mutex> lock(state.event_wait_mutex);
    return state.event_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), []() {
        return state.event_tail.load(std::memory_order_relaxed) != state.event_head.load(std::memory_order_acquire) ||
            !state.event_subscriber.load(std::memory_order_acquire);
    });
}

uint64_t xray_event_dropped() {
    return state.event_dropped.load(std::memory_order_relaxed);
}

uint64_t xray_monotonic_ms() {
    return now_monotonic_ms();
}

void xray_event_run_start(int32_t run_id, int32_t slot_id, int32_t prompt_tokens) {
    auto event = make_event(xray_event_type::run_start, run_id, slot_id);
    event.prompt_tokens = prompt_tokens;
    event.capture_mode = xray_get_capture_mode();
    event.caps = xray_get_graph_capabilities();
    enqueue_event(event);
}

void xray_event_phase_changed(int32_t run_id, int32_t slot_id, xray_phase phase, int32_t cached_tokens, int32_t prompt_tokens_processed) {
    auto event = make_event(xray_event_type::phase, run_id, slot_id);
    event.phase = phase;
    event.cached_tokens = cached_tokens;
    event.prompt_tokens_processed = prompt_tokens_processed;
    enqueue_event(event);
}

void xray_event_prefill_progress(int32_t run_id, int32_t slot_id, int32_t processed, int32_t total) {
    auto event = make_event(xray_event_type::prefill_progress, run_id, slot_id);
    event.prefill_processed = processed;
    event.prefill_total = total;
    enqueue_event(event);
}

void xray_event_lens(int32_t run_id, int32_t slot_id, int32_t token_index, const xray_lens_layer_result & lens) {
    auto event = make_event(xray_event_type::lens, run_id, slot_id);
    event.token_index = token_index;
    event.layer_index = lens.layer;
    event.lens_count = std::min(lens.count, XRAY_LENS_TOP_K);
    for (int32_t i = 0; i < event.lens_count; ++i) {
        event.lens_top[i] = lens.top[i];
    }
    enqueue_event(event);
}

void xray_event_token(int32_t run_id, int32_t slot_id, int32_t token_index, int32_t token_id) {
    auto event = make_event(xray_event_type::token, run_id, slot_id);
    event.token_index = token_index;
    if (xray_event_token_ids_enabled()) {
        event.token_id = token_id;
    }
    enqueue_event(event);
}

void xray_event_stop(int32_t run_id, int32_t slot_id, int32_t generated_tokens, const char * reason) {
    auto event = make_event(xray_event_type::stop, run_id, slot_id);
    event.generated_tokens = generated_tokens;
    if (reason != nullptr) {
        std::strncpy(event.stop_reason, reason, sizeof(event.stop_reason) - 1);
    }
    enqueue_event(event);
}

namespace {
xray_steer_status build_steer_status_locked() {
    xray_steer_status st{};
    st.alpha = state.steer_alpha;
    st.layer_min = state.steer_layer_min;
    st.layer_max = state.steer_layer_max;
    st.vector_layers = static_cast<int32_t>(state.steer_dirs.size());
    st.gain_overrides = static_cast<int32_t>(state.steer_gains.size());
    int32_t n_count = 0;
    for (const auto & kv : state.steer_neurons) {
        n_count += static_cast<int32_t>(kv.second.size());
    }
    st.neuron_overrides = n_count;
    const int32_t rm = state.steer_record_mode.load(std::memory_order_acquire);
    st.record_side = rm == 1 ? "A" : rm == 2 ? "B" : "none";
    const bool has_steer = (!state.steer_dirs.empty() && std::fabs(state.steer_alpha) > 1e-5f);
    st.active = !state.steer_gains.empty() || n_count > 0 || has_steer;
    state.steer_neurons_active.store(n_count > 0, std::memory_order_release);
    state.steer_active.store(st.active, std::memory_order_release);
    return st;
}
} // namespace

xray_steer_status xray_steer_get_status() {
    std::lock_guard<std::mutex> lock(state.steer_mutex);
    return build_steer_status_locked();
}

xray_steer_status xray_steer_set_gain(int32_t layer, float gain) {
    std::lock_guard<std::mutex> lock(state.steer_mutex);
    if (layer < 0) {
        state.steer_gains.clear();
    } else {
        const float clamped = std::max(0.0f, std::min(2.0f, gain));
        if (std::fabs(clamped - 1.0f) <= 1e-4f) {
            state.steer_gains.erase(layer);
        } else {
            state.steer_gains[layer] = clamped;
        }
    }
    return build_steer_status_locked();
}

xray_steer_status xray_steer_set_neuron(int32_t layer, int32_t neuron, float delta) {
    std::lock_guard<std::mutex> lock(state.steer_mutex);
    if (layer < 0) {
        state.steer_neurons.clear();
    } else if (neuron >= 0) {
        const float clamped = std::max(-10.0f, std::min(10.0f, delta));
        auto & vec = state.steer_neurons[layer];
        vec.erase(std::remove_if(vec.begin(), vec.end(), [neuron](const auto & p) { return p.first == neuron; }), vec.end());
        if (std::fabs(clamped) > 1e-5f) {
            vec.push_back({ neuron, clamped });
        }
        if (vec.empty()) {
            state.steer_neurons.erase(layer);
        }
    }
    return build_steer_status_locked();
}

xray_steer_status xray_steer_set_alpha(float alpha, int32_t layer_min, int32_t layer_max) {
    std::lock_guard<std::mutex> lock(state.steer_mutex);
    state.steer_alpha = std::max(-3.0f, std::min(3.0f, alpha));
    state.steer_layer_min = std::max(0, layer_min);
    state.steer_layer_max = std::max(state.steer_layer_min, layer_max);
    return build_steer_status_locked();
}

xray_steer_status xray_steer_set_record(const std::string & side) {
    std::lock_guard<std::mutex> lock(state.steer_mutex);
    if (side == "A") {
        state.steer_sum_a.clear();
        state.steer_cnt_a.clear();
        state.steer_record_mode.store(1, std::memory_order_release);
    } else if (side == "B") {
        state.steer_sum_b.clear();
        state.steer_cnt_b.clear();
        state.steer_record_mode.store(2, std::memory_order_release);
    } else if (side == "finalize") {
        state.steer_record_mode.store(0, std::memory_order_release);
        state.steer_dirs.clear();
        for (const auto & kv : state.steer_sum_a) {
            const int32_t l = kv.first;
            auto bit = state.steer_sum_b.find(l);
            if (bit == state.steer_sum_b.end()) continue;
            const int32_t ca = state.steer_cnt_a[l];
            const int32_t cb = state.steer_cnt_b[l];
            if (ca <= 0 || cb <= 0 || kv.second.size() != bit->second.size()) continue;
            const size_t dim = kv.second.size();
            std::vector<float> diff(dim);
            for (size_t i = 0; i < dim; ++i) {
                diff[i] = static_cast<float>((bit->second[i] / static_cast<double>(cb)) - (kv.second[i] / static_cast<double>(ca)));
            }
            state.steer_dirs.emplace(l, std::move(diff));
        }
    } else if (side == "clear") {
        state.steer_record_mode.store(0, std::memory_order_release);
        state.steer_sum_a.clear();
        state.steer_cnt_a.clear();
        state.steer_sum_b.clear();
        state.steer_cnt_b.clear();
        state.steer_dirs.clear();
        state.steer_alpha = 0.0f;
    } else {
        state.steer_record_mode.store(0, std::memory_order_release);
    }
    return build_steer_status_locked();
}

xray_steer_status xray_steer_reset_all() {
    std::lock_guard<std::mutex> lock(state.steer_mutex);
    state.steer_record_mode.store(0, std::memory_order_release);
    state.steer_gains.clear();
    state.steer_neurons.clear();
    state.steer_sum_a.clear();
    state.steer_cnt_a.clear();
    state.steer_sum_b.clear();
    state.steer_cnt_b.clear();
    state.steer_dirs.clear();
    state.steer_alpha = 0.0f;
    state.steer_layer_min = 0;
    state.steer_layer_max = 999;
    return build_steer_status_locked();
}

namespace {
struct xray_shutdown {
    ~xray_shutdown() {
        state.stopping.store(true, std::memory_order_relaxed);
        if (state.writer.joinable()) {
            state.writer.join();
        }
        free_lens_resources();
    }
} shutdown_guard;
}
