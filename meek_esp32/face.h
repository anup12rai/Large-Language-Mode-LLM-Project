// MEEK face: animated robot expressions on a 0.96" SSD1306 OLED (128x64, I2C) plus two touch sensors.
// Everything runs in its own task on core 0, so the face keeps moving while MEEK records, thinks or talks.
// Put this file in the SAME folder as meek_esp32.ino. The pins (OLED_SDA, OLED_SCL, TOUCH_HEAD_PIN,
// TOUCH_SECOND_PIN) are defined in the .ino before this file is included.
// Libraries: "Adafruit SSD1306" and "Adafruit GFX Library" (Library Manager).
#pragma once
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#ifndef OLED_ADDR
#define OLED_ADDR 0x3C
#endif
#ifndef TOUCH_ACTIVE
#define TOUCH_ACTIVE HIGH            // TTP223 touch modules output HIGH when touched
#endif
#define FACE_SLEEP_AFTER_MS 120000UL // the face falls asleep after 2 minutes without activity
#define ACTIVE(until) ((int32_t)((until) - millis()) > 0)

enum UiState : uint8_t { UI_IDLE, UI_LISTENING, UI_THINKING, UI_SPEAKING, UI_SLEEP };
enum Emo : uint8_t { E_HAPPY, E_EXCITED, E_SAD, E_ANGRY, E_LOVING, E_SURPRISED, E_THINKING, E_SLEEPING, E_LISTENING };

static Adafruit_SSD1306 oled(128, 64, &Wire, -1);
static bool oledOk = false;
static volatile UiState uiState = UI_IDLE;
static volatile Emo uiEmotion = E_HAPPY;
static volatile uint32_t uiEmotionUntil = 0;
static volatile uint32_t uiActivity = 0;
static volatile Emo reactEmo = E_HAPPY;
static volatile uint32_t reactUntil = 0;
static char alertTitle[16] = "";
static char alertText[80] = "";
static volatile uint32_t alertUntil = 0;

// ---------- Called from the main sketch ----------

static void faceState(UiState s) {
  if (s == UI_IDLE && uiState == UI_SPEAKING) uiEmotionUntil = millis() + 4000;   // keep the mood a moment after talking
  uiState = s;
  uiActivity = millis();
}

static void faceEmotion(const String &name) {
  Emo e = E_HAPPY;
  if (name == "excited") e = E_EXCITED;
  else if (name == "sad") e = E_SAD;
  else if (name == "angry") e = E_ANGRY;
  else if (name == "loving") e = E_LOVING;
  else if (name == "surprised") e = E_SURPRISED;
  uiEmotion = e;
}

// Full-screen notice on the OLED (title max 10 characters) and a line on the Serial Monitor.
static void faceAlert(const char* title, const char* text, uint32_t ms) {
  Serial.printf("[ALERT] %s: %s\n", title, text);
  strlcpy(alertText, text, sizeof(alertText));
  strlcpy(alertTitle, title, sizeof(alertTitle));
  alertUntil = millis() + ms;
  uiActivity = millis();
}

static void faceClearAlert() { alertUntil = 0; }

// ---------- Drawing helpers ----------

static void thickLine(int x0, int y0, int x1, int y1, int t) {
  for (int i = 0; i < t; i++) oled.drawLine(x0, y0 + i, x1, y1 + i, WHITE);
}

static void heart(int cx, int cy, int s) {
  int r = s / 2;
  oled.fillCircle(cx - r, cy - r / 2, r, WHITE);
  oled.fillCircle(cx + r, cy - r / 2, r, WHITE);
  oled.fillTriangle(cx - s, cy - r / 2 + 1, cx + s, cy - r / 2 + 1, cx, cy + s, WHITE);
}

// up = true: smile (middle lower than the ends). up = false: frown.
static void curve(int cx, int y, int w, int depth, bool up) {
  for (int i = -w; i <= w; i++) {
    int off = depth - (depth * i * i) / (w * w);
    int yy = up ? y + off : y + depth - off;
    oled.drawPixel(cx + i, yy, WHITE);
    oled.drawPixel(cx + i, yy + 1, WHITE);
  }
}

static void mouthOpen(int cx, int y, int w, int h) {
  int r = h / 2 < 4 ? h / 2 : 4;
  oled.fillRoundRect(cx - w / 2, y, w, h, r, WHITE);
}

static int talkH(uint32_t t) {
  static const uint8_t p[] = {3, 9, 5, 11, 4, 8};
  return p[(t / 110) % 6];
}

static void closedEye(int cx, int cy) { thickLine(cx - 10, cy, cx + 10, cy, 3); }

static void drawFace(Emo e, bool talking, uint32_t t) {
  const int LX = 36, RX = 92, EY = 24;
  const int xs[2] = {LX, RX};
  bool blink = (t % 4300) < 130;

  switch (e) {
    case E_HAPPY:
      for (int k = 0; k < 2; k++) {
        thickLine(xs[k] - 11, EY + 5, xs[k], EY - 5, 3);
        thickLine(xs[k], EY - 5, xs[k] + 11, EY + 5, 3);
      }
      if (talking) mouthOpen(64, 44, 24, talkH(t)); else curve(64, 44, 16, 6, true);
      break;

    case E_EXCITED: {
      int bob = (int)((t / 120) % 2) * 2;
      for (int k = 0; k < 2; k++) {
        if (blink) { closedEye(xs[k], EY); continue; }
        oled.fillRoundRect(xs[k] - 14, EY - 16 + bob, 28, 32, 10, WHITE);
        oled.fillCircle(xs[k], EY + bob, 8, BLACK);
        oled.fillCircle(xs[k] - 3, EY - 3 + bob, 3, WHITE);
      }
      if (talking) mouthOpen(64, 44, 28, talkH(t) + 2); else mouthOpen(64, 44, 26, 13);
      if ((t / 200) % 2) {
        oled.drawLine(6, 6, 6, 16, WHITE); oled.drawLine(1, 11, 11, 11, WHITE);
        oled.drawLine(121, 6, 121, 16, WHITE); oled.drawLine(116, 11, 126, 11, WHITE);
      }
      break;
    }

    case E_SAD:
      for (int k = 0; k < 2; k++) {
        if (blink) { closedEye(xs[k], EY + 2); continue; }
        oled.fillRoundRect(xs[k] - 12, EY - 10, 24, 24, 9, WHITE);
        oled.fillCircle(xs[k], EY + 5, 6, BLACK);
      }
      thickLine(LX - 12, EY - 15, LX + 10, EY - 22, 2);   // brows: inner ends higher
      thickLine(RX - 10, EY - 22, RX + 12, EY - 15, 2);
      oled.fillCircle(RX + 6, EY + 16 + (t / 70) % 16, 2, WHITE);   // falling tear
      if (talking) mouthOpen(64, 46, 18, talkH(t) - 1 < 3 ? 3 : talkH(t) - 1); else curve(64, 48, 14, 5, false);
      break;

    case E_ANGRY: {
      int j = ((t / 90) % 2);
      for (int k = 0; k < 2; k++) {
        int cx = xs[k] + j;
        oled.fillRoundRect(cx - 14, EY - 12, 28, 24, 6, WHITE);
        if (k == 0) oled.fillTriangle(cx - 14, EY - 12, cx + 14, EY - 12, cx + 14, EY + 2, BLACK);
        else oled.fillTriangle(cx + 14, EY - 12, cx - 14, EY - 12, cx - 14, EY + 2, BLACK);
        oled.fillCircle(cx + (k == 0 ? 4 : -4), EY + 3, 4, BLACK);
      }
      if (talking) mouthOpen(64, 46, 20, talkH(t)); else curve(64, 48, 14, 4, false);
      break;
    }

    case E_LOVING: {
      int pulse = (int)((t / 150) % 2);
      heart(LX, EY, 10 + pulse);
      heart(RX, EY, 10 + pulse);
      for (int i = 0; i < 2; i++) {
        int y = 62 - (int)((t / 45 + i * 30) % 64);
        if (y > 4) heart(i ? 118 : 10, y, 3);
      }
      if (talking) mouthOpen(64, 44, 22, talkH(t)); else curve(64, 44, 14, 6, true);
      break;
    }

    case E_SURPRISED:
      for (int k = 0; k < 2; k++) {
        oled.fillCircle(xs[k], EY, 13, WHITE);
        oled.fillCircle(xs[k], EY, 4, BLACK);
        thickLine(xs[k] - 10, EY - 19, xs[k] + 10, EY - 19, 2);
      }
      if (talking) mouthOpen(64, 44, 18, talkH(t) + 4); else { oled.drawCircle(64, 50, 6, WHITE); oled.drawCircle(64, 50, 5, WHITE); }
      break;

    case E_THINKING:
      for (int k = 0; k < 2; k++) {
        if (blink) { closedEye(xs[k], EY); continue; }
        oled.fillRoundRect(xs[k] - 11, EY - 13, 22, 26, 8, WHITE);
        oled.fillCircle(xs[k] + 4, EY - 5, 5, BLACK);
      }
      thickLine(LX - 10, EY - 19, LX + 8, EY - 19, 2);
      thickLine(RX - 6, EY - 19, RX + 12, EY - 23, 2);
      thickLine(54, 50, 74, 48, 2);
      for (int i = 0; i < 3; i++) if ((t / 300) % 4 > i) oled.fillCircle(100 + i * 8, 56, 2, WHITE);
      break;

    case E_LISTENING:
      for (int k = 0; k < 2; k++) {
        oled.fillCircle(xs[k], EY, 12, WHITE);
        oled.fillCircle(xs[k], EY + 1, 5, BLACK);
      }
      for (int i = 0; i < 3; i++) {
        int h = 4 + (int)(((t / 80 + i * 5) % 7) * 2);
        oled.fillRoundRect(4 + i * 6, 32 - h / 2, 3, h, 1, WHITE);
        oled.fillRoundRect(121 - i * 6, 32 - h / 2, 3, h, 1, WHITE);
      }
      oled.drawCircle(64, 50, 3, WHITE);
      break;

    case E_SLEEPING:
      for (int k = 0; k < 2; k++) {
        thickLine(xs[k] - 10, EY, xs[k], EY + 5, 2);
        thickLine(xs[k], EY + 5, xs[k] + 10, EY, 2);
      }
      oled.drawCircle(64, 48, 2 + (int)((t / 700) % 2), WHITE);
      oled.setTextColor(WHITE);
      for (int i = 0; i < 3; i++) {
        int ph = (int)((t / 60 + i * 20) % 60);
        oled.setTextSize(i == 2 ? 2 : 1);
        oled.setCursor(94 + i * 8 + ph / 10, 40 - ph / 2 - i * 3);
        oled.print("z");
      }
      oled.setTextSize(1);
      break;
  }
}

static void drawAlert() {
  oled.fillRect(0, 0, 128, 20, WHITE);
  oled.setTextColor(BLACK);
  oled.setTextSize(2);
  int w = (int)strlen(alertTitle) * 12;
  oled.setCursor(w < 128 ? (128 - w) / 2 : 0, 3);
  oled.print(alertTitle);
  oled.setTextColor(WHITE);
  oled.setTextSize(1);
  oled.setCursor(0, 26);
  oled.print(alertText);
}

// ---------- The face task ----------

static void faceTask(void*) {
  bool prevHead = false, prevSecond = false;
  uint32_t lastHead = 0, lastSecond = 0;
  int headCount = 0, secondCount = 0;
  static const Emo headSeq[3] = {E_LOVING, E_HAPPY, E_EXCITED};      // head: loving, happy, playful
  static const Emo secondSeq[3] = {E_SURPRISED, E_ANGRY, E_EXCITED};  // second sensor: surprised, angry, playful

  for (;;) {
    uint32_t t = millis();
    bool head = digitalRead(TOUCH_HEAD_PIN) == TOUCH_ACTIVE;
    bool second = digitalRead(TOUCH_SECOND_PIN) == TOUCH_ACTIVE;
    UiState st = uiState;

    if (head && !prevHead && t - lastHead > 300) {
      lastHead = t;
      Serial.println("Touch: head");
      if (st == UI_IDLE || st == UI_SLEEP) {
        reactEmo = headSeq[headCount++ % 3];
        reactUntil = t + 2500;
        uiActivity = t;
        uiState = UI_IDLE;
        st = UI_IDLE;
      }
    }
    if (second && !prevSecond && t - lastSecond > 300) {
      lastSecond = t;
      Serial.println("Touch: second sensor");
      if (st == UI_IDLE || st == UI_SLEEP) {
        reactEmo = secondSeq[secondCount++ % 3];
        reactUntil = t + 2500;
        uiActivity = t;
        uiState = UI_IDLE;
        st = UI_IDLE;
      }
    }
    prevHead = head;
    prevSecond = second;

    if (st == UI_IDLE && !ACTIVE(reactUntil) && t - uiActivity > FACE_SLEEP_AFTER_MS) {
      uiState = UI_SLEEP;
      st = UI_SLEEP;
    }

    oled.clearDisplay();
    oled.setTextColor(WHITE);
    if (ACTIVE(alertUntil)) {
      drawAlert();
    } else {
      Emo e = E_HAPPY;
      bool talk = false;
      if (st == UI_IDLE && ACTIVE(reactUntil)) e = reactEmo;
      else if (st == UI_LISTENING) e = E_LISTENING;
      else if (st == UI_THINKING) e = E_THINKING;
      else if (st == UI_SPEAKING) { e = uiEmotion; talk = true; }
      else if (st == UI_SLEEP) e = E_SLEEPING;
      else e = ACTIVE(uiEmotionUntil) ? uiEmotion : E_HAPPY;
      drawFace(e, talk, t);
    }
    oled.display();
    vTaskDelay(pdMS_TO_TICKS(66));
  }
}

// Returns false (and the sketch keeps working without a screen) if the OLED is not found.
static bool faceBegin() {
  pinMode(TOUCH_HEAD_PIN, INPUT);
  pinMode(TOUCH_SECOND_PIN, INPUT);
  Wire.begin(OLED_SDA, OLED_SCL);
  Wire.setClock(400000);
  if (!oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
    Serial.println("OLED not found. Check SDA/SCL wiring and the I2C address (0x3C or 0x3D). Continuing without a screen.");
    return false;
  }
  oledOk = true;
  uiActivity = millis();
  oled.clearDisplay();
  oled.setTextColor(WHITE);
  oled.setTextSize(2);
  oled.setCursor(34, 24);
  oled.print("MEEK");
  oled.display();
  xTaskCreatePinnedToCore(faceTask, "face", 6144, nullptr, 1, nullptr, 0);
  return true;
}