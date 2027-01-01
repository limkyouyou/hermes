#include <Arduino.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>
#include <Wire.h>
#include <Protocentral_TMF8829.h>
#include <esp_timer.h>

// ==================================================
// Hardware configuration
// ==================================================

constexpr uint32_t I2C_HZ = 400000;

// Set to 16 or 8 to restore the lower-resolution modes.
constexpr int GRID_SIDE = 32;
static_assert(GRID_SIDE == 8 || GRID_SIDE == 16 || GRID_SIDE == 32, "Unsupported grid");
constexpr size_t GRID_ZONES = GRID_SIDE * GRID_SIDE;
static_assert(GRID_ZONES <= TMF8829_MAX_ZONES, "Sensor buffer too small");
constexpr tmf8829_mode_t GRID_MODE =
    GRID_SIDE == 32 ? TMF8829_MODE_32X32 :
    GRID_SIDE == 16 ? TMF8829_MODE_16X16 : TMF8829_MODE_8X8;

#if ARDUINO_USB_CDC_ON_BOOT && ARDUINO_USB_MODE
#pragma message("Hermes transport: Hardware USB CDC/JTAG")
#elif ARDUINO_USB_CDC_ON_BOOT
#pragma message("Hermes transport: Native USB CDC")
#else
#pragma message("Hermes transport: UART0; check throughput before evaluation")
#endif

TMF8829 sensor;
tmf8829_frame_t frame;

// ==================================================
// Binary protocol configuration
// ==================================================

constexpr size_t PAYLOAD_SIZE = GRID_ZONES * 4;

uint8_t packet[24 + PAYLOAD_SIZE + 4];

uint32_t sequence = 0;

// Acquisition owns packet. FreeRTOS copies it into a one-item queue.
// While USB is busy, keep only the latest pending frame. Sequence
// numbers still count acquisitions so the host can observe drops.
QueueHandle_t pendingFrame = nullptr;
static uint8_t outgoing[sizeof(packet)];
static volatile uint32_t shortWrites = 0;

void sendFrames(void*) {
    for (;;) {
        if (xQueueReceive(pendingFrame, outgoing, portMAX_DELAY) == pdTRUE) {
            // Never retry a stale suffix. The receiver can resync on HRMS.
            if (Serial.write(outgoing, sizeof(outgoing)) != sizeof(outgoing)) {
                ++shortWrites;
            }
        }
    }
}

// ==================================================
// Little-endian integer serialization
// ==================================================

void putLE(size_t offset, uint64_t value, size_t bytes) {
    for (size_t i = 0; i < bytes; ++i) {
        packet[offset + i] = uint8_t(value >> (8 * i));
    }
}

// ==================================================
// CRC-32 checksum
// Compatible with Python zlib.crc32()
// ==================================================

uint32_t packetCRC(size_t length) {
    uint32_t crc = 0xFFFFFFFFu;

    for (size_t i = 0; i < length; ++i) {
        crc ^= packet[i];

        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1)
                ^ ((crc & 1) ? 0xEDB88320u : 0u);
        }
    }

    return ~crc;
}

// ==================================================
// Binary frame encoding
// ==================================================

void encodeFrame(uint64_t timestamp) {

    // Magic identifier
    packet[0] = 'H';
    packet[1] = 'R';
    packet[2] = 'M';
    packet[3] = 'S';

    // Protocol version
    packet[4] = 1;

    // Frame dimensions
    packet[5] = frame.rows;
    packet[6] = frame.cols;

    // Reserved flags
    packet[7] = 0;

    // Frame sequence number
    putLE(8, ++sequence, 4);

    // Acquisition timestamp in microseconds
    putLE(12, timestamp, 8);

    // Payload length in bytes
    putLE(20, PAYLOAD_SIZE, 4);

    // Encode measurements in row-major order
    size_t pos = 24;

    for (int y = 0; y < GRID_SIDE; ++y) {
        for (int x = 0; x < GRID_SIDE; ++x) {

            // Distance in quarter-millimetre units
            putLE(pos, 4u * frame.distanceMmAt(x, y), 2);

            // Raw confidence
            packet[pos + 2] = frame.confidenceAt(x, y);

            // Library-provided validity
            packet[pos + 3] =
                frame.isValidAt(x, y) ? 1 : 0;

            pos += 4;
        }
    }

    // CRC-32 over header and payload
    putLE(pos, packetCRC(pos), 4);
}

// ==================================================
// Fatal initialization error handling
// ==================================================

void haltStream(const char* message) {
    while (true) {
        Serial.println(message);
        delay(2000);
    }
}

void printDiagnosticRegister(const char* name, uint8_t reg) {
    Wire.beginTransmission(0x41);
    Wire.write(reg);

    uint8_t error = Wire.endTransmission(false);

    if (error != 0) {
        Serial.printf("%s: I2C error %u\n", name, error);
        return;
    }

    size_t received = Wire.requestFrom(
        (uint8_t)0x41,
        (size_t)1
    );

    if (received != 1) {
        Serial.printf("%s: Read failed\n", name);
        return;
    }

    uint8_t value = Wire.read();

    Serial.printf("%s: 0x%02X\n", name, value);
}


void diagnoseStartFailure() {
    while (true) {
        Serial.println("=== Measurement Start Failure ===");

        printDiagnosticRegister("APP_ID", 0x00);
        printDiagnosticRegister("CMD_STAT", 0x08);
        printDiagnosticRegister("INT_STATUS", 0xE1);

        Serial.println("--------------------------------");

        delay(2000);
    }
}

// ==================================================
// Sensor initialization
// ==================================================

void setup() {
    Serial.begin(115200);
    delay(3000);

    pendingFrame = xQueueCreate(1, sizeof(packet));
    if (!pendingFrame) haltStream("ERROR: packet queue");

    if (!Wire.begin(D4, D5, I2C_HZ)) {
        haltStream("ERROR: I2C");
    }

    sensor.setEnablePin(-1);

    if (!sensor.begin()) {
        haltStream("ERROR: sensor");
    }

    if (sensor.loadFirmware() != TMF8829_OK) {
        haltStream("ERROR: firmware");
    }

    if (sensor.setMeasurementMode(GRID_MODE)
        != TMF8829_OK) {
        haltStream("ERROR: mode");
    }

    tmf8829_status_t startStatus = sensor.startMeasurement();

    switch (startStatus) {
        case TMF8829_OK:
            break;

        case TMF8829_ERR_I2C:
            haltStream("ERROR: start - I2C failure");
            break;

        case TMF8829_ERR_NOT_RUNNING_APP:
            haltStream("ERROR: start - Application not running");
            break;

        case TMF8829_ERR_APP_CMD:
            diagnoseStartFailure();
            break;

        default:
            haltStream("ERROR: start - Unknown failure");
            break;
    }

    // Verify the configured I2C clock
    if (Wire.getClock() != I2C_HZ) {
        haltStream("ERROR: unexpected I2C clock");
    }
    if (xTaskCreatePinnedToCore(sendFrames, "HermesUSB", 4096, nullptr, 1,
                                nullptr, 0) != pdPASS) {
        haltStream("ERROR: USB task");
    }
}

// ==================================================
// Continuous frame acquisition and transmission
// ==================================================

void loop() {

    if (!sensor.dataReady()) {
        delay(1);
        return;
    }

    if (sensor.readFrame(&frame) != TMF8829_OK) {
        delay(5);
        return;
    }

    uint64_t timestamp = esp_timer_get_time();

    // Reject unexpected frame dimensions
    if (frame.rows != GRID_SIDE ||
        frame.cols != GRID_SIDE ||
        frame.zone_count != GRID_ZONES) {

        haltStream("ERROR: dimensions");
    }

    encodeFrame(timestamp);

    xQueueOverwrite(pendingFrame, packet);
}
