#include "uart_protocol.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "driver/uart.h"
#include "esp_clk_tree.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_psram.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mbedtls/base64.h"
#include "sdkconfig.h"

#include "camera_driver.h"
#include "tflm_engine.h"

namespace {

constexpr uart_port_t kUartPort = UART_NUM_0;
constexpr int kBaudRate = 460800;
constexpr int kRxBufSize = 8192;
constexpr int kTxBufSize = 8192;

constexpr size_t kImageBytes = 48 * 48;  // 2304 bytes
constexpr size_t kMaxPayloadBytes = 4096;
constexpr size_t kBase64BufSize = 3200;  // 2304 bytes -> 3072 chars + NUL
constexpr size_t kTxLineBufSize = 4096;

constexpr int64_t kHeaderByteTimeoutUs = 250000LL;   // 250 ms
constexpr int64_t kPayloadTimeoutUs    = 1500000LL;  // 1500 ms total deadline

uint8_t s_rx_payload[kMaxPayloadBytes];
uint8_t s_cam_roi[kImageBytes];
char s_b64_buf[kBase64BufSize];
char s_tx_buf[kTxLineBufSize];

uint32_t get_cpu_mhz() {
    uint32_t cpu_hz = 0;
    if (esp_clk_tree_src_get_freq_hz(
            SOC_MOD_CLK_CPU, ESP_CLK_TREE_SRC_FREQ_PRECISION_CACHED, &cpu_hz) != ESP_OK ||
        cpu_hz == 0) {
        return static_cast<uint32_t>(CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    }
    return cpu_hz / 1000000U;
}

size_t get_free_sram() {
    return heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
}

size_t get_free_psram() {
    return heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
}

size_t get_total_psram() {
    return esp_psram_is_initialized() ? esp_psram_get_size() : 0;
}

void uart_send_all(const char* data, size_t len) {
    if (data == nullptr || len == 0) {
        return;
    }
    constexpr size_t kChunkSize = 256;
    size_t offset = 0;
    while (offset < len) {
        const size_t chunk = std::min(kChunkSize, len - offset);
        uart_write_bytes(kUartPort, data + offset, chunk);
        uart_wait_tx_done(kUartPort, pdMS_TO_TICKS(100));
        offset += chunk;
    }
}

void write_tx_line(int len) {
    if (len > 0 && static_cast<size_t>(len) < sizeof(s_tx_buf)) {
        uart_send_all(s_tx_buf, static_cast<size_t>(len));
    }
}

void send_error_json(uint8_t cmd, const char* err_msg) {
    const int n = std::snprintf(
        s_tx_buf, sizeof(s_tx_buf),
        "@DMS:{\"ok\":false,\"cmd\":%u,\"err\":\"%s\"}\n",
        static_cast<unsigned>(cmd),
        (err_msg != nullptr) ? err_msg : "unknown_error");
    write_tx_line(n);
}

void handle_switch_model(uint16_t payload_len) {
    if (payload_len != 1) {
        send_error_json(uart_proto::kCmdSwitchModel, "invalid_payload_len");
        return;
    }

    const uint8_t raw_id = s_rx_payload[0];
    if (raw_id != MODEL_BASELINE && raw_id != MODEL_PRUNED) {
        send_error_json(uart_proto::kCmdSwitchModel, "invalid_model_id");
        return;
    }

    if (!tflm_load_model(static_cast<ModelId>(raw_id))) {
        send_error_json(uart_proto::kCmdSwitchModel, "model_load_failed");
        return;
    }

    const ModelInfo info = tflm_get_model_info();
    const int n = std::snprintf(
        s_tx_buf, sizeof(s_tx_buf),
        "@DMS:{\"ok\":true,\"cmd\":1,\"model\":\"%s\",\"model_id\":%u,"
        "\"arena_bytes\":%lu,\"arena_cap_bytes\":%lu,\"arena_loc\":\"%s\","
        "\"flash_bytes\":%lu,\"free_sram\":%lu,\"free_psram\":%lu,"
        "\"in_type\":\"%s\",\"in_scale\":%.8f,\"in_zp\":%ld,"
        "\"out_type\":\"%s\",\"out_scale\":%.8f,\"out_zp\":%ld}\n",
        info.model_name,
        static_cast<unsigned>(info.model_id),
        static_cast<unsigned long>(info.arena_used_bytes),
        static_cast<unsigned long>(info.arena_cap_bytes),
        info.arena_location,
        static_cast<unsigned long>(info.model_flash_bytes),
        static_cast<unsigned long>(get_free_sram()),
        static_cast<unsigned long>(get_free_psram()),
        info.input_type,
        static_cast<double>(info.input_scale),
        static_cast<long>(info.input_zero_point),
        info.output_type,
        static_cast<double>(info.output_scale),
        static_cast<long>(info.output_zero_point));
    write_tx_line(n);
}

void handle_infer_image(uint16_t payload_len) {
    if (payload_len != kImageBytes) {
        send_error_json(uart_proto::kCmdInferImage, "invalid_image_len");
        return;
    }

    InferenceResult res = {};
    if (!run_inference(s_rx_payload, &res)) {
        send_error_json(uart_proto::kCmdInferImage, "inference_failed");
        return;
    }

    const ModelInfo info = tflm_get_model_info();
    const int n = std::snprintf(
        s_tx_buf, sizeof(s_tx_buf),
        "@DMS:{\"ok\":true,\"cmd\":2,\"model\":\"%s\",\"model_id\":%u,"
        "\"pred\":%d,\"probs\":[%.4f,%.4f],\"latency_us\":%lu,"
        "\"arena_bytes\":%lu,\"arena_loc\":\"%s\",\"flash_bytes\":%lu,"
        "\"free_sram\":%lu,\"free_psram\":%lu}\n",
        info.model_name,
        static_cast<unsigned>(info.model_id),
        res.pred_class,
        static_cast<double>(res.prob_class0),
        static_cast<double>(res.prob_class1),
        static_cast<unsigned long>(res.latency_us),
        static_cast<unsigned long>(info.arena_used_bytes),
        info.arena_location,
        static_cast<unsigned long>(info.model_flash_bytes),
        static_cast<unsigned long>(get_free_sram()),
        static_cast<unsigned long>(get_free_psram()));
    write_tx_line(n);
}

void handle_capture_live(uint16_t payload_len) {
    if (payload_len != 0) {
        send_error_json(uart_proto::kCmdCaptureLive, "unexpected_payload");
        return;
    }

    if (!camera_is_ready() || !camera_capture_roi_48x48(s_cam_roi)) {
        send_error_json(uart_proto::kCmdCaptureLive, "camera_grab_failed");
        return;
    }

    InferenceResult res = {};
    if (!run_inference(s_cam_roi, &res)) {
        send_error_json(uart_proto::kCmdCaptureLive, "inference_failed");
        return;
    }

    size_t b64_len = 0;
    const int b64_rc = mbedtls_base64_encode(
        reinterpret_cast<unsigned char*>(s_b64_buf),
        sizeof(s_b64_buf) - 1,
        &b64_len,
        s_cam_roi,
        kImageBytes);
    if (b64_rc != 0 || b64_len >= sizeof(s_b64_buf)) {
        send_error_json(uart_proto::kCmdCaptureLive, "base64_encode_failed");
        return;
    }
    s_b64_buf[b64_len] = '\0';

    const ModelInfo info = tflm_get_model_info();
    const int n = std::snprintf(
        s_tx_buf, sizeof(s_tx_buf),
        "@DMS:{\"ok\":true,\"cmd\":3,\"model\":\"%s\",\"model_id\":%u,"
        "\"pred\":%d,\"probs\":[%.4f,%.4f],\"latency_us\":%lu,"
        "\"arena_bytes\":%lu,\"arena_loc\":\"%s\",\"flash_bytes\":%lu,"
        "\"free_sram\":%lu,\"free_psram\":%lu,\"img_b64\":\"%s\"}\n",
        info.model_name,
        static_cast<unsigned>(info.model_id),
        res.pred_class,
        static_cast<double>(res.prob_class0),
        static_cast<double>(res.prob_class1),
        static_cast<unsigned long>(res.latency_us),
        static_cast<unsigned long>(info.arena_used_bytes),
        info.arena_location,
        static_cast<unsigned long>(info.model_flash_bytes),
        static_cast<unsigned long>(get_free_sram()),
        static_cast<unsigned long>(get_free_psram()),
        s_b64_buf);
    write_tx_line(n);
}

void handle_sys_info(uint16_t payload_len) {
    if (payload_len != 0) {
        send_error_json(uart_proto::kCmdSysInfo, "unexpected_payload");
        return;
    }

    const ModelInfo info = tflm_get_model_info();
    const int n = std::snprintf(
        s_tx_buf, sizeof(s_tx_buf),
        "@DMS:{\"ok\":true,\"cmd\":4,\"cpu_mhz\":%lu,\"camera_ready\":%s,"
        "\"model\":\"%s\",\"model_id\":%u,\"loaded\":%s,"
        "\"flash_bytes\":%lu,\"arena_bytes\":%lu,\"arena_cap_bytes\":%lu,"
        "\"arena_loc\":\"%s\",\"free_sram\":%lu,\"free_psram\":%lu,"
        "\"total_psram\":%lu,\"in_type\":\"%s\",\"in_scale\":%.8f,"
        "\"in_zp\":%ld,\"out_type\":\"%s\",\"out_scale\":%.8f,\"out_zp\":%ld}\n",
        static_cast<unsigned long>(get_cpu_mhz()),
        camera_is_ready() ? "true" : "false",
        info.model_name,
        static_cast<unsigned>(info.model_id),
        info.loaded ? "true" : "false",
        static_cast<unsigned long>(info.model_flash_bytes),
        static_cast<unsigned long>(info.arena_used_bytes),
        static_cast<unsigned long>(info.arena_cap_bytes),
        info.arena_location,
        static_cast<unsigned long>(get_free_sram()),
        static_cast<unsigned long>(get_free_psram()),
        static_cast<unsigned long>(get_total_psram()),
        info.input_type,
        static_cast<double>(info.input_scale),
        static_cast<long>(info.input_zero_point),
        info.output_type,
        static_cast<double>(info.output_scale),
        static_cast<long>(info.output_zero_point));
    write_tx_line(n);
}

void dispatch_command(uint8_t cmd, uint16_t payload_len) {
    switch (cmd) {
        case uart_proto::kCmdSwitchModel:
            handle_switch_model(payload_len);
            break;
        case uart_proto::kCmdInferImage:
            handle_infer_image(payload_len);
            break;
        case uart_proto::kCmdCaptureLive:
            handle_capture_live(payload_len);
            break;
        case uart_proto::kCmdSysInfo:
            handle_sys_info(payload_len);
            break;
        default:
            send_error_json(cmd, "unknown_cmd");
            break;
    }
}

bool read_exact_bytes(uint8_t* dst, size_t len, int64_t total_timeout_us) {
    size_t received = 0;
    const int64_t deadline = esp_timer_get_time() + total_timeout_us;

    while (received < len) {
        const int64_t now = esp_timer_get_time();
        if (now >= deadline) {
            return false;
        }
        const int64_t remain_ms = std::max<int64_t>(1, (deadline - now) / 1000LL);
        const TickType_t wait_ticks = pdMS_TO_TICKS(static_cast<uint32_t>(std::min<int64_t>(remain_ms, 50)));
        const size_t remain = len - received;
        const int n = uart_read_bytes(kUartPort, dst + received, remain, wait_ticks);
        if (n > 0) {
            received += static_cast<size_t>(n);
        }
    }
    return true;
}

}  // namespace

bool uart_protocol_init() {
    std::fflush(stdout);
    vTaskDelay(pdMS_TO_TICKS(50));

    uart_config_t uart_config = {};
    uart_config.baud_rate = kBaudRate;
    uart_config.data_bits = UART_DATA_8_BITS;
    uart_config.parity = UART_PARITY_DISABLE;
    uart_config.stop_bits = UART_STOP_BITS_1;
    uart_config.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
    uart_config.rx_flow_ctrl_thresh = 122;
    uart_config.source_clk = UART_SCLK_DEFAULT;

    if (!uart_is_driver_installed(kUartPort)) {
        if (uart_driver_install(kUartPort, kRxBufSize, kTxBufSize, 0, nullptr, 0) != ESP_OK) {
            return false;
        }
    }
    if (uart_param_config(kUartPort, &uart_config) != ESP_OK) {
        return false;
    }
    if (uart_set_pin(kUartPort, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE,
                     UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE) != ESP_OK) {
        return false;
    }

    uart_flush_input(kUartPort);
    esp_log_level_set("*", ESP_LOG_ERROR);
    return true;
}

void uart_protocol_send_ready() {
    const ModelInfo info = tflm_get_model_info();
    const int n = std::snprintf(
        s_tx_buf, sizeof(s_tx_buf),
        "@DMS:{\"ok\":true,\"cmd\":0,\"event\":\"ready\","
        "\"camera_ready\":%s,\"model\":\"%s\",\"loaded\":%s}\n",
        camera_is_ready() ? "true" : "false",
        info.model_name,
        info.loaded ? "true" : "false");
    write_tx_line(n);
}

void uart_protocol_poll_and_process() {
    uint8_t byte = 0;

    // Wait for first sync byte 0xAA
    if (uart_read_bytes(kUartPort, &byte, 1, pdMS_TO_TICKS(20)) <= 0) {
        return;
    }
    if (byte != uart_proto::kSyncByte0) {
        return;
    }

    // Handle repeated 0xAA bytes cleanly before checking 0x55
    while (true) {
        if (!read_exact_bytes(&byte, 1, kHeaderByteTimeoutUs)) {
            return;
        }
        if (byte == uart_proto::kSyncByte1) {
            break;
        }
        if (byte != uart_proto::kSyncByte0) {
            return;
        }
    }

    uint8_t hdr[3] = {0, 0, 0};  // CMD, LEN_L, LEN_H
    if (!read_exact_bytes(hdr, sizeof(hdr), kHeaderByteTimeoutUs)) {
        return;
    }

    const uint8_t cmd = hdr[0];
    const uint16_t payload_len =
        static_cast<uint16_t>(hdr[1]) | (static_cast<uint16_t>(hdr[2]) << 8);

    if (payload_len > kMaxPayloadBytes) {
        uart_flush_input(kUartPort);
        send_error_json(cmd, "payload_too_large");
        return;
    }

    if (payload_len > 0) {
        if (!read_exact_bytes(s_rx_payload, payload_len, kPayloadTimeoutUs)) {
            uart_flush_input(kUartPort);
            send_error_json(cmd, "rx_timeout");
            return;
        }
    }

    dispatch_command(cmd, payload_len);
}
