#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "camera_driver.h"
#include "tflm_engine.h"
#include "uart_protocol.h"

extern "C" void app_main(void) {
    // 1. Initialize OV2640 camera first so DMA/PSRAM allocations occur once at boot;
    //    continues smoothly with camera_ready=false on failure.
    camera_init();

    // 2. Switch UART0 to 460800 baud and silence non-error logs before loading TFLM.
    uart_protocol_init();

    // 3. Load Pruned Int8 model by default (attempts Internal SRAM first).
    if (!tflm_load_model(MODEL_PRUNED)) {
        tflm_load_model(MODEL_BASELINE);
    }

    uart_protocol_send_ready();

    while (true) {
        uart_protocol_poll_and_process();
        vTaskDelay(pdMS_TO_TICKS(5));
    }
}
