// 명령 해석과 안전 규칙 (하드웨어와 무관한 부분)
#pragma once
#include <stdlib.h>
#include <string.h>

const int N_CH = 6;                       // pitch, roll, 앞왼, 앞오, 뒤왼, 뒤오
const int MIN_US[N_CH] = {1240, 1240, 1000, 1000, 1000, 1000};   // config/hardware.yaml과 같게
const int MAX_US[N_CH] = {1760, 1760, 2000, 2000, 2000, 2000};
const int WHEEL_STOP_US[4] = {1500, 1500, 1500, 1500};           // 바퀴가 실제로 멈추는 펄스로 맞출 것
const unsigned long TIMEOUT_MS = 200;     // 이 시간 동안 명령이 없으면 바퀴 정지

struct MotorState {
  int us[N_CH] = {1500, 1500, 1500, 1500, 1500, 1500};
  bool active = false;                    // 첫 명령을 받기 전에는 신호를 내지 않음
  unsigned long last_ms = 0;
};

inline void stopWheels(MotorState &s) {
  for (int i = 0; i < 4; i++) s.us[2 + i] = WHEEL_STOP_US[i];
}

// "M,번호,p1,...,p6" 또는 "STOP". 형식이 조금이라도 틀리면 무시하고 false
inline bool handleLine(MotorState &s, const char *line, unsigned long now) {
  if (strcmp(line, "STOP") == 0) { stopWheels(s); return true; }
  if (strncmp(line, "M,", 2) != 0) return false;
  long v[N_CH + 1];
  const char *p = line + 2;
  for (int i = 0; i <= N_CH; i++) {
    char *end;
    v[i] = strtol(p, &end, 10);
    if (end == p || *end != (i < N_CH ? ',' : '\0')) return false;
    p = end + 1;
  }
  for (int i = 0; i < N_CH; i++)
    if (v[i + 1] < 500 || v[i + 1] > 2500) return false;           // 깨진 값
  for (int i = 0; i < N_CH; i++)
    s.us[i] = v[i + 1] < MIN_US[i] ? MIN_US[i] : v[i + 1] > MAX_US[i] ? MAX_US[i] : (int)v[i + 1];
  s.active = true;
  s.last_ms = now;
  return true;
}

inline void watchdog(MotorState &s, unsigned long now) {           // 캐노피는 마지막 각도를 유지 (떨어지지 않게)
  if (s.active && now - s.last_ms > TIMEOUT_MS) stopWheels(s);
}
