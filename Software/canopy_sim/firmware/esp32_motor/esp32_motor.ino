// 캐노피 로봇 모터 보드 (ESP32, Arduino). Jetson에서 USB로 50 Hz 명령을 받아 서보 6개를 움직인다.
// ★ 서보 전원은 ESP32가 아니라 별도 전원에서. 접지(GND)는 서로 연결.
#include "protocol.h"

const int PINS[N_CH] = {13, 32, 25, 26, 27, 33};   // ESP32 DevKit (WROOM). 14번은 켜질 때 신호가 나올 수 있어 쓰지 않음
const int BITS = 14;                               // 20 ms / 16384 = 1.2 µs 단위

MotorState st;
char buf[96];
int len = 0;
bool attached = false, overflow = false;

void attachAll() {
  for (int i = 0; i < N_CH; i++) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcAttach(PINS[i], 50, BITS);
#else
    ledcSetup(i, 50, BITS);
    ledcAttachPin(PINS[i], i);
#endif
  }
  attached = true;
}

void writeAll() {
  for (int i = 0; i < N_CH; i++) {
    uint32_t duty = ((uint32_t)st.us[i] << BITS) / 20000;
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(PINS[i], duty);
#else
    ledcWrite(i, duty);
#endif
  }
}

void setup() {
  Serial.begin(115200);
  Serial.println("READY");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      buf[len] = '\0';
      if (!overflow) handleLine(st, buf, millis());
      len = 0; overflow = false;
    } else if (len < (int)sizeof(buf) - 1) {
      buf[len++] = c;
    } else {
      overflow = true;
    }
  }
  watchdog(st, millis());
  if (st.active) {
    if (!attached) attachAll();
    writeAll();
  }
  delay(2);
}
