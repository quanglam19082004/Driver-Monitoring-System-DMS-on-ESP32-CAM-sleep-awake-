#include "camera_driver.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "esp_camera.h"
#include "esp_log.h"

namespace {

constexpr const char* TAG = "camera_driver";

// AI-Thinker ESP32-CAM pinout
constexpr int CAM_PIN_PWDN  = 32;
constexpr int CAM_PIN_RESET = -1;
constexpr int CAM_PIN_XCLK  = 0;
constexpr int CAM_PIN_SIOD  = 26;
constexpr int CAM_PIN_SIOC  = 27;

constexpr int CAM_PIN_D7    = 35;  // Y9
constexpr int CAM_PIN_D6    = 34;  // Y8
constexpr int CAM_PIN_D5    = 39;  // Y7
constexpr int CAM_PIN_D4    = 36;  // Y6
constexpr int CAM_PIN_D3    = 21;  // Y5
constexpr int CAM_PIN_D2    = 19;  // Y4
constexpr int CAM_PIN_D1    = 18;  // Y3
constexpr int CAM_PIN_D0    = 5;   // Y2

constexpr int CAM_PIN_VSYNC = 25;
constexpr int CAM_PIN_HREF  = 23;
constexpr int CAM_PIN_PCLK  = 22;

constexpr int kRoiSize = 48;

bool s_camera_ready = false;

}  // namespace

bool camera_init() {
    camera_config_t config = {};
    config.pin_pwdn = CAM_PIN_PWDN;
    config.pin_reset = CAM_PIN_RESET;
    config.pin_xclk = CAM_PIN_XCLK;
    config.pin_sccb_sda = CAM_PIN_SIOD;
    config.pin_sccb_scl = CAM_PIN_SIOC;

    config.pin_d7 = CAM_PIN_D7;
    config.pin_d6 = CAM_PIN_D6;
    config.pin_d5 = CAM_PIN_D5;
    config.pin_d4 = CAM_PIN_D4;
    config.pin_d3 = CAM_PIN_D3;
    config.pin_d2 = CAM_PIN_D2;
    config.pin_d1 = CAM_PIN_D1;
    config.pin_d0 = CAM_PIN_D0;

    config.pin_vsync = CAM_PIN_VSYNC;
    config.pin_href = CAM_PIN_HREF;
    config.pin_pclk = CAM_PIN_PCLK;

    config.xclk_freq_hz = 20000000;
    config.ledc_timer = LEDC_TIMER_0;
    config.ledc_channel = LEDC_CHANNEL_0;

    config.pixel_format = PIXFORMAT_GRAYSCALE;
    config.frame_size = FRAMESIZE_QQVGA;  // 160x120
    config.jpeg_quality = 12;
    config.fb_count = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_LATEST;

    const esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "esp_camera_init failed (0x%x). Continuing without camera.",
                 static_cast<unsigned>(err));
        s_camera_ready = false;
        return false;
    }

    sensor_t* sensor = esp_camera_sensor_get();
    if (sensor != nullptr && sensor->set_contrast != nullptr) {
        sensor->set_contrast(sensor, 1);
    }

    s_camera_ready = true;
    ESP_LOGI(TAG, "OV2640 initialized (QQVGA 160x120 grayscale, 1:1 center 48x48 ROI)");
    return true;
}

bool camera_is_ready() {
    return s_camera_ready;
}

bool camera_capture_roi_48x48(uint8_t* out_48x48) {
    if (!s_camera_ready || out_48x48 == nullptr) {
        return false;
    }

    camera_fb_t* fb = esp_camera_fb_get();
    if (fb == nullptr) {
        return false;
    }

    const int width = static_cast<int>(fb->width);
    const int height = static_cast<int>(fb->height);
    const size_t expected_bytes = static_cast<size_t>(width) * static_cast<size_t>(height);

    if (fb->format != PIXFORMAT_GRAYSCALE ||
        width < kRoiSize || height < kRoiSize ||
        fb->len < expected_bytes) {
        esp_camera_fb_return(fb);
        return false;
    }

    // 1:1 Center Crop 48x48 from 160x120 (start_x=56, start_y=36) to magnify the eye region.
    const int start_x = (width - kRoiSize) / 2;
    const int start_y = (height - kRoiSize) / 2;
    const uint8_t* src = fb->buf;

    for (int oy = 0; oy < kRoiSize; ++oy) {
        const uint8_t* src_row = src + (start_y + oy) * width + start_x;
        std::memcpy(out_48x48 + oy * kRoiSize, src_row, kRoiSize);
    }

    esp_camera_fb_return(fb);
    return true;
}
