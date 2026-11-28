#ifndef TFLM_ENGINE_H
#define TFLM_ENGINE_H

#include <cstddef>
#include <cstdint>

enum ModelId : uint8_t {
    MODEL_BASELINE = 0,
    MODEL_PRUNED   = 1,
};

struct ModelInfo {
    ModelId model_id;
    const char* model_name;
    bool loaded;
    size_t model_flash_bytes;
    size_t arena_cap_bytes;
    size_t arena_used_bytes;
    const char* arena_location;
    const char* input_type;
    float input_scale;
    int32_t input_zero_point;
    const char* output_type;
    float output_scale;
    int32_t output_zero_point;
};

struct InferenceResult {
    float prob_class0;  // Class 0: Awake
    float prob_class1;  // Class 1: Sleepy
    int pred_class;     // 0 = Awake, 1 = Sleepy
    uint32_t latency_us;
};

/**
 * @brief Load Baseline (0) or Pruned (1) model into TFLM interpreter.
 *        Frees any previously loaded interpreter and tensor arena first.
 */
bool tflm_load_model(ModelId model_id);

/**
 * @brief Unload active interpreter and release tensor arena memory.
 */
void tflm_unload_model();

/**
 * @brief Run Int8/Float32 inference on a 48x48 grayscale image (2304 bytes).
 */
bool run_inference(const uint8_t* img_48x48, InferenceResult* out);

/**
 * @brief Return metadata, RAM arena telemetry, and quantization parameters.
 */
ModelInfo tflm_get_model_info();

#endif  // TFLM_ENGINE_H
