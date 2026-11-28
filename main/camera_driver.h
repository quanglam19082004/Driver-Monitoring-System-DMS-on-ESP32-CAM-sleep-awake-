#ifndef CAMERA_DRIVER_H
#define CAMERA_DRIVER_H

#include <cstdint>

/**
 * @brief Initialize AI-Thinker ESP32-CAM OV2640 sensor in QQVGA grayscale mode.
 *        Does not abort on hardware failure; marks camera_ready = false instead.
 */
bool camera_init();

/**
 * @brief Returns true if OV2640 camera initialized successfully.
 */
bool camera_is_ready();

/**
 * @brief Capture one frame from OV2640 and center-crop a 1:1 48x48 grayscale
 *        ROI (2304 bytes) from the middle of the 160x120 QQVGA frame.
 */
bool camera_capture_roi_48x48(uint8_t* out_48x48);

#endif  // CAMERA_DRIVER_H
