#include "tflm_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"

#include "tensorflow/lite/micro/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "model_baseline_data.h"
#include "model_pruned_data.h"

namespace {

constexpr const char* TAG = "tflm_engine";

constexpr size_t kImageWidth = 48;
constexpr size_t kImageHeight = 48;
constexpr size_t kImagePixels = kImageWidth * kImageHeight;

constexpr size_t kArenaSizeBaseline = 260 * 1024;
constexpr size_t kArenaSizePruned   = 100 * 1024;

// Placement-new storage avoids dynamic heap fragmentation for the interpreter wrapper.
alignas(alignof(tflite::MicroInterpreter)) uint8_t s_interpreter_storage[sizeof(tflite::MicroInterpreter)];
tflite::MicroInterpreter* s_interpreter = nullptr;
uint8_t* s_tensor_arena = nullptr;
TfLiteTensor* s_input_tensor = nullptr;
TfLiteTensor* s_output_tensor = nullptr;

ModelInfo s_info = {
    MODEL_PRUNED,
    "none",
    false,
    0,
    0,
    0,
    "NONE",
    "unknown",
    0.0f,
    0,
    "unknown",
    0.0f,
    0,
};

const char* tensor_type_name(TfLiteType type) {
    switch (type) {
        case kTfLiteInt8:
            return "int8";
        case kTfLiteUInt8:
            return "uint8";
        case kTfLiteFloat32:
            return "float32";
        default:
            return "other";
    }
}

void feed_task_wdt_if_subscribed() {
    if (esp_task_wdt_status(nullptr) == ESP_OK) {
        esp_task_wdt_reset();
    }
}

tflite::MicroMutableOpResolver<16>& get_op_resolver() {
    static tflite::MicroMutableOpResolver<16> resolver;
    static bool initialized = false;
    if (!initialized) {
        resolver.AddConv2D();
        resolver.AddDepthwiseConv2D();
        resolver.AddMaxPool2D();
        resolver.AddMean();
        resolver.AddFullyConnected();
        resolver.AddSoftmax();
        resolver.AddReshape();
        resolver.AddQuantize();
        resolver.AddDequantize();
        resolver.AddRelu();
        resolver.AddAdd();
        resolver.AddMul();
        initialized = true;
    }
    return resolver;
}

uint8_t* allocate_arena(size_t size_bytes, const char** out_location) {
    // Prefer internal SRAM for lowest latency; fall back to PSRAM if SRAM lacks contiguous space.
    uint8_t* ptr = static_cast<uint8_t*>(
        heap_caps_aligned_alloc(16, size_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (ptr != nullptr) {
        *out_location = "SRAM";
        return ptr;
    }

    ptr = static_cast<uint8_t*>(
        heap_caps_aligned_alloc(16, size_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (ptr != nullptr) {
        *out_location = "PSRAM";
        return ptr;
    }

    *out_location = "NONE";
    return nullptr;
}

}  // namespace

void tflm_unload_model() {
    if (s_interpreter != nullptr) {
        s_interpreter->~MicroInterpreter();
        s_interpreter = nullptr;
    }
    if (s_tensor_arena != nullptr) {
        heap_caps_free(s_tensor_arena);
        s_tensor_arena = nullptr;
    }
    s_input_tensor = nullptr;
    s_output_tensor = nullptr;

    s_info.loaded = false;
    s_info.model_flash_bytes = 0;
    s_info.arena_cap_bytes = 0;
    s_info.arena_used_bytes = 0;
    s_info.arena_location = "NONE";
}

bool tflm_load_model(ModelId model_id) {
    if (model_id != MODEL_BASELINE && model_id != MODEL_PRUNED) {
        ESP_LOGE(TAG, "Invalid model_id: %u", static_cast<unsigned>(model_id));
        return false;
    }

    if (s_info.loaded && s_info.model_id == model_id && s_interpreter != nullptr) {
        return true;
    }

    tflm_unload_model();

    const unsigned char* model_data = nullptr;
    size_t model_len = 0;
    size_t arena_cap = 0;
    const char* model_name = nullptr;

    if (model_id == MODEL_BASELINE) {
        model_data = g_model_baseline_data;
        model_len = static_cast<size_t>(g_model_baseline_data_len);
        arena_cap = kArenaSizeBaseline;
        model_name = "baseline";
    } else {
        model_data = g_model_pruned_data;
        model_len = static_cast<size_t>(g_model_pruned_data_len);
        arena_cap = kArenaSizePruned;
        model_name = "pruned";
    }

    const tflite::Model* model = tflite::GetModel(model_data);
    if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Model schema mismatch for %s", model_name);
        return false;
    }

    const char* arena_loc = "NONE";
    s_tensor_arena = allocate_arena(arena_cap, &arena_loc);
    if (s_tensor_arena == nullptr) {
        ESP_LOGE(TAG, "Failed to allocate %u bytes tensor arena for %s",
                 static_cast<unsigned>(arena_cap), model_name);
        return false;
    }

    tflite::MicroMutableOpResolver<16>& resolver = get_op_resolver();
    s_interpreter = new (s_interpreter_storage) tflite::MicroInterpreter(
        model, resolver, s_tensor_arena, arena_cap);

    if (s_interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors() failed for %s", model_name);
        tflm_unload_model();
        return false;
    }

    s_input_tensor = s_interpreter->input(0);
    s_output_tensor = s_interpreter->output(0);
    if (s_input_tensor == nullptr || s_output_tensor == nullptr) {
        ESP_LOGE(TAG, "Missing input or output tensor for %s", model_name);
        tflm_unload_model();
        return false;
    }

    s_info.model_id = model_id;
    s_info.model_name = model_name;
    s_info.loaded = true;
    s_info.model_flash_bytes = model_len;
    s_info.arena_cap_bytes = arena_cap;
    s_info.arena_used_bytes = s_interpreter->arena_used_bytes();
    s_info.arena_location = arena_loc;

    s_info.input_type = tensor_type_name(s_input_tensor->type);
    s_info.input_scale = s_input_tensor->params.scale;
    s_info.input_zero_point = s_input_tensor->params.zero_point;

    s_info.output_type = tensor_type_name(s_output_tensor->type);
    s_info.output_scale = s_output_tensor->params.scale;
    s_info.output_zero_point = s_output_tensor->params.zero_point;

    ESP_LOGI(TAG, "Loaded %s: flash=%u B, arena=%u/%u B (%s)",
             s_info.model_name,
             static_cast<unsigned>(s_info.model_flash_bytes),
             static_cast<unsigned>(s_info.arena_used_bytes),
             static_cast<unsigned>(s_info.arena_cap_bytes),
             s_info.arena_location);
    return true;
}

bool run_inference(const uint8_t* img_48x48, InferenceResult* out) {
    if (!s_info.loaded || s_interpreter == nullptr || s_input_tensor == nullptr ||
        s_output_tensor == nullptr || img_48x48 == nullptr || out == nullptr) {
        return false;
    }

    const float in_scale = s_input_tensor->params.scale;
    const int32_t in_zp = s_input_tensor->params.zero_point;
    const bool use_unit_range = (in_scale < 0.05f);

    if (s_input_tensor->type == kTfLiteInt8) {
        if (s_input_tensor->bytes < kImagePixels || in_scale <= 0.0f) {
            return false;
        }
        int8_t* dst = s_input_tensor->data.int8;
        for (size_t i = 0; i < kImagePixels; ++i) {
            const float val = use_unit_range
                ? (static_cast<float>(img_48x48[i]) / 255.0f)
                : static_cast<float>(img_48x48[i]);
            int32_t q = static_cast<int32_t>(std::round(val / in_scale)) + in_zp;
            if (q < -128) {
                q = -128;
            } else if (q > 127) {
                q = 127;
            }
            dst[i] = static_cast<int8_t>(q);
        }
    } else if (s_input_tensor->type == kTfLiteFloat32) {
        if (s_input_tensor->bytes < kImagePixels * sizeof(float)) {
            return false;
        }
        float* dst = s_input_tensor->data.f;
        for (size_t i = 0; i < kImagePixels; ++i) {
            dst[i] = static_cast<float>(img_48x48[i]) / 255.0f;
        }
    } else if (s_input_tensor->type == kTfLiteUInt8) {
        if (s_input_tensor->bytes < kImagePixels || in_scale <= 0.0f) {
            return false;
        }
        uint8_t* dst = s_input_tensor->data.uint8;
        for (size_t i = 0; i < kImagePixels; ++i) {
            const float val = use_unit_range
                ? (static_cast<float>(img_48x48[i]) / 255.0f)
                : static_cast<float>(img_48x48[i]);
            int32_t q = static_cast<int32_t>(std::round(val / in_scale)) + in_zp;
            if (q < 0) {
                q = 0;
            } else if (q > 255) {
                q = 255;
            }
            dst[i] = static_cast<uint8_t>(q);
        }
    } else {
        return false;
    }

    feed_task_wdt_if_subscribed();
    const int64_t t_start = esp_timer_get_time();
    const TfLiteStatus invoke_status = s_interpreter->Invoke();
    const int64_t t_end = esp_timer_get_time();
    feed_task_wdt_if_subscribed();

    if (invoke_status != kTfLiteOk) {
        return false;
    }

    out->latency_us = static_cast<uint32_t>(t_end - t_start);

    const float out_scale = s_output_tensor->params.scale;
    const int32_t out_zp = s_output_tensor->params.zero_point;
    float p0 = 0.0f;
    float p1 = 0.0f;

    if (s_output_tensor->type == kTfLiteInt8) {
        if (s_output_tensor->bytes < 2) {
            return false;
        }
        p0 = static_cast<float>(static_cast<int32_t>(s_output_tensor->data.int8[0]) - out_zp) * out_scale;
        p1 = static_cast<float>(static_cast<int32_t>(s_output_tensor->data.int8[1]) - out_zp) * out_scale;
    } else if (s_output_tensor->type == kTfLiteFloat32) {
        if (s_output_tensor->bytes < 2 * sizeof(float)) {
            return false;
        }
        p0 = s_output_tensor->data.f[0];
        p1 = s_output_tensor->data.f[1];
    } else if (s_output_tensor->type == kTfLiteUInt8) {
        if (s_output_tensor->bytes < 2) {
            return false;
        }
        p0 = static_cast<float>(static_cast<int32_t>(s_output_tensor->data.uint8[0]) - out_zp) * out_scale;
        p1 = static_cast<float>(static_cast<int32_t>(s_output_tensor->data.uint8[1]) - out_zp) * out_scale;
    } else {
        return false;
    }

    out->prob_class0 = std::max(0.0f, std::min(1.0f, p0));
    out->prob_class1 = std::max(0.0f, std::min(1.0f, p1));
    out->pred_class = (out->prob_class1 > out->prob_class0) ? 1 : 0;
    return true;
}

ModelInfo tflm_get_model_info() {
    return s_info;
}
