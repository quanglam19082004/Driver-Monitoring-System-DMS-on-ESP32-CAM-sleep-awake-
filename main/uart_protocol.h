#ifndef UART_PROTOCOL_H
#define UART_PROTOCOL_H

#include <cstdint>

namespace uart_proto {

constexpr uint8_t kSyncByte0 = 0xAA;
constexpr uint8_t kSyncByte1 = 0x55;

constexpr uint8_t kCmdSwitchModel = 0x01;
constexpr uint8_t kCmdInferImage  = 0x02;
constexpr uint8_t kCmdCaptureLive = 0x03;
constexpr uint8_t kCmdSysInfo     = 0x04;

}  // namespace uart_proto

/**
 * @brief Install UART_NUM_0 driver at 460800 baud (8192 RX / 8192 TX) and
 *        restrict ESP-IDF log level to ESP_LOG_ERROR to keep JSON framing clean.
 */
bool uart_protocol_init();

/**
 * @brief Poll UART0 for binary frames [0xAA, 0x55, CMD, LEN_L, LEN_H, PAYLOAD]
 *        and send one @DMS:{...}\n response line per processed command.
 */
void uart_protocol_poll_and_process();

/**
 * @brief Send startup status JSON line once UART0 is ready.
 */
void uart_protocol_send_ready();

#endif  // UART_PROTOCOL_H
