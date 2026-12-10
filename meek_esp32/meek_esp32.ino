// MEEK ESP32-S3 voice assistant. Needs face.h in the same folder.
// Board: "ESP32S3 Dev Module", PSRAM enabled, USB CDC On Boot enabled, ESP32 core 3.x
// Libraries: ArduinoJson 7, ESP_I2S (comes with the core), MP3DecoderHelix, Adafruit SSD1306, Adafruit GFX

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <Preferences.h>
#include <time.h>
#include <ESP_I2S.h>
#include <MP3DecoderHelix.h>
#include "esp_heap_caps.h"

using namespace libhelix;

class BufSink : public Stream {
public:
  uint8_t* out;
  size_t cap;
  size_t len = 0;

  BufSink(uint8_t* o, size_t c) : out(o), cap(c) {}

  size_t write(uint8_t c) override {
    if (len < cap) out[len++] = c;
    return 1;
  }
  size_t write(const uint8_t* b, size_t n) override {
    size_t k = n < cap - len ? n : cap - len;
    memcpy(out + len, b, k);
    len += k;
    return n;
  }
  int available() override { return 0; }
  int read() override { return -1; }
  int peek() override { return -1; }
  void flush() override {}
};

// ---------- Settings you must fill in (the web panel can change most of them later) ----------

// First-boot WiFi. After that the web panel can change it, and the board remembers the new one.
// If a new WiFi from the panel does not work, the board falls back to the old one.
// The ESP32-S3 only supports 2.4 GHz WiFi. Spelling and capital letters must be exact.
#define DEFAULT_WIFI_SSID     "YOUR_WIFI_NAME"
#define DEFAULT_WIFI_PASSWORD "YOUR_WIFI_PASSWORD"

// Groq key for speech-to-text. Leave "" and set it in the web panel instead.
#define DEFAULT_STT_KEY       ""

// Must be the same as APP_API_KEY on Render.
#define APP_KEY               "YOUR_APP_API_KEY"

// Used so the server remembers this device between messages.
// Must be the same as DEVICE_USER_ID on the server (default meek_esp32).
#define DEVICE_ID             "meek_esp32"

// Microphone (INMP441)
#define I2S_BCLK 4
#define I2S_WS   5
#define I2S_DIN  6

// Speaker (MAX98357A)
#define SPK_DOUT 7
#define SPK_LRC  16
#define SPK_BCLK 17
#define SPK_GAIN 3   // software volume: 1 = normal, 2 to 4 = louder

// Buzzer: use a PASSIVE buzzer. Buzzer + to GPIO 10, - to GND.
#define BUZZER_PIN 10

// OLED 0.96" (SSD1306, I2C) and two touch sensors (TTP223 type, output HIGH when touched)
#define OLED_SDA          1
#define OLED_SCL          2
#define TOUCH_HEAD_PIN    11
#define TOUCH_SECOND_PIN  12
#include "face.h"

#define SAMPLE_RATE 16000

// Wire = the "speak" button: connect GPIO 8 to GPIO 9 while talking
#define WIRE_OUT_PIN 8
#define WIRE_IN_PIN  9
#define DEBOUNCE_MS  30

#define MAX_RECORD_SECONDS 30
#define MIN_RECORD_MS      400
#define MIN_PEAK           250
#define TARGET_PEAK        20000
#define MAX_GAIN           8

// Silence trimming (smaller upload = faster speech-to-text)
#define TRIM_WINDOW   160    // 10 ms
#define TRIM_PAD_PRE  3200   // keep 200 ms before speech
#define TRIM_PAD_POST 4800   // keep 300 ms after speech

#define FRAMES_PER_BLOCK 256
#define WAV_HEADER_SIZE  44
#define PREFIX_ROOM      512
#define SUFFIX_ROOM      64
#define MAX_SAMPLES      (SAMPLE_RATE * MAX_RECORD_SECONDS)
#define BUFFER_SIZE      (PREFIX_ROOM + WAV_HEADER_SIZE + MAX_SAMPLES * 2 + SUFFIX_ROOM)

#define WIFI_TIMEOUT_MS         8000    // time allowed for the connect step (after the scan)
#define HTTP_CONNECT_TIMEOUT_MS 5000
#define HTTP_TIMEOUT_MS         30000
#define MAX_ATTEMPTS            2

// Voice output
#define TTS_URL               "https://jarvic-tts.onrender.com/api/tts"
#define TTS_HEALTH_URL        "https://jarvic-tts.onrender.com/health"
#define TTS_TIMEOUT_MS        60000
#define TTS_FIRST_CHUNK_BYTES 110   // small first chunk = MEEK starts talking sooner
#define TTS_CHUNK_BYTES       300
#define TTS_SEND_LANG         1

// Speech-to-text (Groq)
#define STT_URL    "https://api.groq.com/openai/v1/audio/transcriptions"
#define STT_MODEL  "whisper-large-v3-turbo"
#define BOUNDARY   "MeekEsp32Boundary"

// Your own AI server (also hosts the web panel at /ui)
#define API_URL          "https://large-language-mode-llm-project.onrender.com/chat"
#define API_WAKE_URL     "https://large-language-mode-llm-project.onrender.com/"
#define CONFIG_URL       "https://large-language-mode-llm-project.onrender.com/device/config"
#define REPORT_URL       "https://large-language-mode-llm-project.onrender.com/device/report"
#define API_TIMEOUT_MS   60000

#define CONFIG_POLL_MS   10000UL   // how often the board checks the web panel settings
#define KEEPALIVE_MS     480000UL  // wake the TTS server every 8 minutes while idle
#define REPORT_RETRY_MS  15000UL   // retry a failed key status report this often

// Alarms and birthday song
#define MAX_ALARMS       10
#define BIRTHDAY_UNIT_MS 110       // length of one 16th note
#define BIRTHDAY_SPEAK   1         // 1 = after the tune, MEEK also says "Happy birthday <name>!"

const char MULTIPART_PREFIX[] =
  "--" BOUNDARY "\r\n"
  "Content-Disposition: form-data; name=\"model\"\r\n\r\n"
  STT_MODEL "\r\n"
  "--" BOUNDARY "\r\n"
  "Content-Disposition: form-data; name=\"temperature\"\r\n\r\n"
  "0\r\n"
  "--" BOUNDARY "\r\n"
  "Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n"
  "Content-Type: audio/wav\r\n\r\n";

const char MULTIPART_SUFFIX[] = "\r\n--" BOUNDARY "--\r\n";
const char MULTIPART_TYPE[] = "multipart/form-data; boundary=" BOUNDARY;

static_assert(sizeof(MULTIPART_PREFIX) <= PREFIX_ROOM, "prefix too large");
static_assert(sizeof(MULTIPART_SUFFIX) <= SUFFIX_ROOM, "suffix too large");

I2SClass I2S;
I2SClass spk;

// Two persistent TLS connections: one for Groq, one for your Render servers
WiFiClientSecure sttClient;
WiFiClientSecure appClient;
String appHost = "";
HTTPClient http;

uint8_t* audioBuffer = nullptr;
uint8_t* wavStart = nullptr;
int16_t* audio = nullptr;

// Settings kept in flash (changed from the web panel)
Preferences prefs;
String wifiSsid;
String wifiPass;
String sttKey;
int tzOffsetMin = 345;           // Nepal = UTC+5:45
String savedAlarmsJson = "[]";
uint32_t testSeq = 0;
bool testSeqKnown = false;
uint32_t failedWifiVersion = 0xFFFFFFFF;  // panel WiFi version that failed; a new save (new version) retries

// Speech-to-text key status that is sent to the server so the panel can show it
String pendingStt = "";          // "ok", "limit" or "invalid" waiting to be sent
String pendingDetail = "";
String lastSttReported = "";     // last status the server accepted for the current key

// Fast WiFi connect: remembering the router's channel and address skips the scan
String fastSsid = "";
uint8_t fastBssid[6] = {0};
int fastChannel = 0;
volatile int lastDiscReason = 0; // why the last connect attempt failed
String panelWifiErr = "";        // shown in the web panel when a new WiFi could not be joined

struct Alarm {
  int year, month, day, hour, minute;
  bool yearly;
  bool birthday;   // true = birthday song, false = alarm beeps
  String label;
};
Alarm alarms[MAX_ALARMS];
int alarmCount = 0;
uint32_t lastFiredMinute = 0;

unsigned long lastPing = 0;
unsigned long lastCfg = 0;

bool wireState = false;
bool wireRaw = false;
unsigned long wireChangedAt = 0;

int spkRate = 0;

size_t mp3Samples = 0;
int mp3Rate = 0;
int mp3Ch = 0;

void fatal(const char* message) {
  Serial.println(message);
  faceAlert("HW ERROR", message, 3500);
  delay(3000);
  ESP.restart();
}

bool wireConnected() {
  bool raw = digitalRead(WIRE_IN_PIN) == LOW;
  unsigned long now = millis();
  if (raw != wireRaw) {
    wireRaw = raw;
    wireChangedAt = now;
  }
  if (wireRaw != wireState && now - wireChangedAt >= DEBOUNCE_MS) {
    wireState = wireRaw;
  }
  return wireState;
}

// ---------- WiFi ----------

void onWifiEvent(arduino_event_id_t event, arduino_event_info_t info) {
  if (event == ARDUINO_EVENT_WIFI_STA_DISCONNECTED) {
    int r = info.wifi_sta_disconnected.reason;
    if (r != 8) lastDiscReason = r;          // 8 = we disconnected on purpose
  } else if (event == ARDUINO_EVENT_WIFI_STA_CONNECTED) {
    lastDiscReason = 0;
  }
}

const char* reasonText(int r) {
  switch (r) {
    case 201: return "network not found (wrong name, out of range, or 5 GHz only)";
    case 2: case 15: case 202: case 204: return "wrong password";
    case 203: case 205: return "the router refused the connection";
    default: return "could not connect";
  }
}

void saveFast(const String &ssid, int ch, const uint8_t* b) {
  bool changed = ssid != fastSsid || ch != fastChannel || memcmp(b, fastBssid, 6) != 0;
  fastSsid = ssid;
  fastChannel = ch;
  memcpy(fastBssid, b, 6);
  if (changed) {
    prefs.putString("fssid", ssid);
    prefs.putUChar("fch", ch);
    prefs.putBytes("fbssid", b, 6);
  }
}

// stopMode: 0 = wait the full time, 1 = stop at the first failure, 2 = stop on wrong password
bool tryBegin(const String &ssid, const String &pass, int ch, const uint8_t* bssid,
              unsigned long timeoutMs, int stopMode) {
  WiFi.disconnect();
  delay(30);
  lastDiscReason = 0;
  if (bssid && ch > 0) WiFi.begin(ssid.c_str(), pass.c_str(), ch, bssid);
  else WiFi.begin(ssid.c_str(), pass.c_str());

  unsigned long start = millis();
  while (millis() - start < timeoutMs) {
    if (WiFi.status() == WL_CONNECTED) return true;
    int r = lastDiscReason;
    if (stopMode == 1 && r != 0) return false;
    if (stopMode == 2 && (r == 2 || r == 15 || r == 202 || r == 204)) return false;
    delay(25);
  }
  return WiFi.status() == WL_CONNECTED;
}

bool connectTo(const String &ssid, const String &pass, unsigned long timeoutMs) {
  unsigned long t0 = millis();
  bool ok = false;

  // 1) Same router as last time: skip the scan (normally 1 to 2 seconds)
  if (ssid == fastSsid && fastChannel > 0) {
    ok = tryBegin(ssid, pass, fastChannel, fastBssid, 3000, 1);
  }

  // 2) Scan, pick the strongest router with this name, connect straight to it
  if (!ok) {
    int ch = 0, best = -1000;
    uint8_t bssid[6] = {0};
    int n = WiFi.scanNetworks(false, true, false, 120);
    for (int i = 0; i < n; i++) {
      if (WiFi.SSID(i) == ssid && WiFi.RSSI(i) > best) {
        best = WiFi.RSSI(i);
        ch = WiFi.channel(i);
        memcpy(bssid, WiFi.BSSID(i), 6);
      }
    }
    WiFi.scanDelete();

    if (ch > 0) {
      Serial.printf("Found \"%s\" on channel %d (%d dBm)\n", ssid.c_str(), ch, best);
      ok = tryBegin(ssid, pass, ch, bssid, timeoutMs, 2);
    } else {
      Serial.printf("\"%s\" is not visible in the scan. Trying anyway (hidden network?)\n", ssid.c_str());
      ok = tryBegin(ssid, pass, 0, nullptr, 4000, 2);
      if (!ok && lastDiscReason == 0) lastDiscReason = 201;
    }
  }

  if (ok) {
    saveFast(ssid, WiFi.channel(), WiFi.BSSID());
    Serial.printf("WiFi connected in %lu ms: %s  IP %s\n", millis() - t0,
                  ssid.c_str(), WiFi.localIP().toString().c_str());
  } else {
    Serial.printf("WiFi failed: %s (code %d)\n", reasonText(lastDiscReason), lastDiscReason);
  }
  return ok;
}

bool ensureWiFi() {
  if (WiFi.status() == WL_CONNECTED) return true;
  Serial.println("Connecting to WiFi...");

  if (wifiSsid == "YOUR_WIFI_NAME")
    Serial.println("!! DEFAULT_WIFI_SSID is still the placeholder. Edit it at the top of the sketch.");

  if (connectTo(wifiSsid, wifiPass, WIFI_TIMEOUT_MS)) return true;

  if (wifiSsid != DEFAULT_WIFI_SSID || wifiPass != DEFAULT_WIFI_PASSWORD) {
    Serial.println("Saved WiFi failed. Trying the built-in WiFi...");
    if (connectTo(DEFAULT_WIFI_SSID, DEFAULT_WIFI_PASSWORD, WIFI_TIMEOUT_MS)) return true;
  }
  faceAlert("NO WIFI", "Cannot join WiFi. Check the name and password.", 5000);
  return false;
}

// Called when the web panel has a different WiFi. Tests it first, keeps the old one if it fails.
// "version" changes every time WiFi is saved in the panel, so saving again retries a failed network.
void applyWifi(const String &ssid, const String &pass, uint32_t version) {
  Serial.println("New WiFi from the web panel: " + ssid);
  appClient.stop();
  sttClient.stop();
  if (connectTo(ssid, pass, WIFI_TIMEOUT_MS)) {
    wifiSsid = ssid;
    wifiPass = pass;
    prefs.putString("ssid", wifiSsid);
    prefs.putString("pass", wifiPass);
    failedWifiVersion = 0xFFFFFFFF;
    panelWifiErr = "";
    Serial.println("Switched to the new WiFi.");
  } else {
    failedWifiVersion = version;
    panelWifiErr = reasonText(lastDiscReason);
    Serial.println("New WiFi did not work (" + panelWifiErr + "). Going back to the old one.");
    ensureWiFi();
  }
}

void loadSettings() {
  if (!prefs.begin("meek", false)) {
    Serial.println("Settings storage error: could not open flash preferences.");
    faceAlert("STORAGE", "Settings memory error. Defaults are used.", 5000);
  }
  wifiSsid = prefs.getString("ssid", DEFAULT_WIFI_SSID);
  wifiPass = prefs.getString("pass", DEFAULT_WIFI_PASSWORD);
  sttKey = prefs.getString("stt", DEFAULT_STT_KEY);
  tzOffsetMin = prefs.getInt("tz", 345);
  testSeqKnown = prefs.isKey("tseq");
  testSeq = prefs.getULong("tseq", 0);
  savedAlarmsJson = prefs.getString("alarms", "[]");

  fastSsid = prefs.getString("fssid", "");
  fastChannel = prefs.getUChar("fch", 0);
  if (prefs.getBytes("fbssid", fastBssid, 6) != 6) fastChannel = 0;
}

void initMicrophone() {
  I2S.setPins(I2S_BCLK, I2S_WS, -1, I2S_DIN);
  if (!I2S.begin(I2S_MODE_STD, SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO)) {
    fatal("Microphone failed. Restarting...");
  }
  Serial.println("INMP441 ready.");
}

// ---------- Speaker ----------

bool setSpeakerFormat(int rate, int channels) {
  if (rate == spkRate) return true;
  if (spkRate != 0) spk.end();
  bool ok = spk.begin(I2S_MODE_STD, rate, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO);
  spkRate = ok ? rate : 0;
  return ok;
}

// Applies volume gain and sends mono or stereo PCM to the stereo speaker output
void writePcm(const int16_t* pcm, size_t samples, int channels) {
  static int16_t out[512];
  size_t i = 0;
  while (i < samples) {
    size_t n = samples - i < 256 ? samples - i : 256;
    size_t count = 0;
    for (size_t k = 0; k < n; k++) {
      int v = pcm[i + k] * SPK_GAIN;
      if (v > 32767) v = 32767;
      if (v < -32768) v = -32768;
      out[count++] = (int16_t)v;
      if (channels == 1) out[count++] = (int16_t)v;
    }
    spk.write((const uint8_t*)out, count * 2);
    i += n;
  }
}

// period 24 = 1000 Hz, period 48 = 500 Hz at 24 kHz
void playTone(int period, int ms) {
  if (!setSpeakerFormat(24000, 2)) return;
  int16_t buf[240];
  for (int i = 0; i < 240; i++) buf[i] = (i % period < period / 2) ? 8000 : -8000;
  int rounds = ms / 10;
  for (int r = 0; r < rounds; r++) writePcm(buf, 240, 1);
}

void errorBeeps() {
  playTone(48, 200);
  delay(150);
  playTone(48, 200);
}

void initSpeaker() {
  spk.setPins(SPK_BCLK, SPK_LRC, SPK_DOUT);
  if (!setSpeakerFormat(24000, 2)) {
    fatal("Speaker failed. Restarting...");
  }
  Serial.println("MAX98357A ready.");
  playTone(24, 250);
}

// ---------- Buzzer (Happy Birthday and alarms) ----------

struct Note {
  uint16_t freq;   // Hz, 0 = rest
  uint8_t units;   // length in 16th notes
};

// Happy Birthday in C major: G G A G C B | G G A G D C | G G G5 E C B A | F F E C D C
const Note BIRTHDAY[] = {
  {392, 3}, {392, 1}, {440, 4}, {392, 4}, {523, 4}, {494, 8},
  {392, 3}, {392, 1}, {440, 4}, {392, 4}, {587, 4}, {523, 8},
  {392, 3}, {392, 1}, {784, 4}, {659, 4}, {523, 4}, {494, 4}, {440, 8},
  {698, 3}, {698, 1}, {659, 4}, {523, 4}, {587, 4}, {523, 8},
};

void initBuzzer() {
  ledcAttach(BUZZER_PIN, 2000, 10);
  ledcWriteTone(BUZZER_PIN, 0);
}

void playBirthdayTune() {
  Serial.println("Playing Happy Birthday...");
  for (size_t i = 0; i < sizeof(BIRTHDAY) / sizeof(BIRTHDAY[0]); i++) {
    int total = BIRTHDAY[i].units * BIRTHDAY_UNIT_MS;
    int gap = total > 60 ? 30 : 10;   // short silence so repeated notes are heard separately
    if (BIRTHDAY[i].freq > 0) ledcWriteTone(BUZZER_PIN, BIRTHDAY[i].freq);
    delay(total - gap);
    ledcWriteTone(BUZZER_PIN, 0);
    delay(gap);
  }
  ledcWriteTone(BUZZER_PIN, 0);
}

// ---------- Recording ----------

void writeWavHeader(uint32_t dataSize) {
  uint32_t fileSize = dataSize + 36;
  uint32_t chunkSize = 16;
  uint16_t audioFormat = 1;
  uint16_t channels = 1;
  uint32_t sampleRate = SAMPLE_RATE;
  uint32_t byteRate = SAMPLE_RATE * 2;
  uint16_t blockAlign = 2;
  uint16_t bitsPerSample = 16;

  memcpy(wavStart, "RIFF", 4);
  memcpy(wavStart + 4, &fileSize, 4);
  memcpy(wavStart + 8, "WAVEfmt ", 8);
  memcpy(wavStart + 16, &chunkSize, 4);
  memcpy(wavStart + 20, &audioFormat, 2);
  memcpy(wavStart + 22, &channels, 2);
  memcpy(wavStart + 24, &sampleRate, 4);
  memcpy(wavStart + 28, &byteRate, 4);
  memcpy(wavStart + 32, &blockAlign, 2);
  memcpy(wavStart + 34, &bitsPerSample, 2);
  memcpy(wavStart + 36, "data", 4);
  memcpy(wavStart + 40, &dataSize, 4);
}

int readBlock(int16_t* out, int limit, int &peak) {
  static int32_t raw[FRAMES_PER_BLOCK * 2];

  size_t bytesRead = I2S.readBytes((char*)raw, sizeof(raw));
  int frames = bytesRead / 8;
  if (frames > limit) frames = limit;

  for (int i = 0; i < frames; i++) {
    int16_t left = raw[i * 2] >> 16;
    int16_t right = raw[i * 2 + 1] >> 16;
    int16_t sample = abs((int)left) >= abs((int)right) ? left : right;
    out[i] = sample;
    int level = abs((int)sample);
    if (level > peak) peak = level;
  }
  return frames;
}

void backgroundTasks();

void waitForWire() {
  static int16_t scratch[FRAMES_PER_BLOCK];
  int peak = 0;
  while (!wireConnected()) {
    readBlock(scratch, FRAMES_PER_BLOCK, peak);
    backgroundTasks();   // settings sync, alarms, keep-alive, key status report
  }
}

int recordWhileConnected(int &peak) {
  int total = 0;
  while (total < MAX_SAMPLES && wireConnected()) {
    total += readBlock(audio + total, MAX_SAMPLES - total, peak);
  }
  return total;
}

// Cuts silence from the start and end so less data is uploaded
int trimSilence(int samples, int peak) {
  int thr = peak / 12;
  if (thr < 120) thr = 120;

  int first = -1, last = -1;
  for (int i = 0; i + TRIM_WINDOW <= samples; i += TRIM_WINDOW) {
    int wp = 0;
    for (int k = 0; k < TRIM_WINDOW; k++) {
      int a = abs((int)audio[i + k]);
      if (a > wp) wp = a;
    }
    if (wp > thr) {
      if (first < 0) first = i;
      last = i + TRIM_WINDOW;
    }
  }
  if (first < 0) return samples;

  int start = first - TRIM_PAD_PRE;
  if (start < 0) start = 0;
  int end = last + TRIM_PAD_POST;
  if (end > samples) end = samples;

  int n = end - start;
  if (start > 0) memmove(audio, audio + start, (size_t)n * 2);
  return n;
}

void normalizeAudio(int samples, int peak) {
  int gain = TARGET_PEAK / peak;
  if (gain > MAX_GAIN) gain = MAX_GAIN;
  if (gain < 2) return;
  for (int i = 0; i < samples; i++) {
    audio[i] *= gain;
  }
}

// ---------- HTTP helpers ----------

String hostOf(const String &url) {
  int s = url.indexOf("://");
  s = (s < 0) ? 0 : s + 3;
  int e = url.indexOf('/', s);
  return e < 0 ? url.substring(s) : url.substring(s, e);
}

// Keep the connection open if the host is the same as last time
void prepareApp(const String &url) {
  String h = hostOf(url);
  if (h != appHost) {
    appClient.stop();
    appHost = h;
  }
}

// groq = true: uses the Groq connection and key. false: uses your own server and sends APP_KEY.
int httpPost(const char* url, const uint8_t* body, size_t length, const char* contentType,
             String &response, bool groq, int timeoutMs) {
  int code = HTTPC_ERROR_CONNECTION_LOST;
  WiFiClientSecure &client = groq ? sttClient : appClient;

  for (int attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
    if (!ensureWiFi()) {
      code = HTTPC_ERROR_CONNECTION_LOST;
      continue;
    }

    response = "";
    if (!groq) prepareApp(String(url));

    if (!http.begin(client, url)) {
      code = HTTPC_ERROR_CONNECTION_REFUSED;
      continue;
    }

    http.setConnectTimeout(HTTP_CONNECT_TIMEOUT_MS);
    http.setTimeout(timeoutMs);
    http.addHeader("Content-Type", contentType);
    if (groq) {
      http.addHeader("Authorization", String("Bearer ") + sttKey);
    } else if (strlen(APP_KEY) > 0) {
      http.addHeader("x-api-key", APP_KEY);
    }

    code = http.POST((uint8_t*)body, length);
    if (code > 0) response = http.getString();
    http.end();

    // success, or an error that retrying cannot fix
    if (code == 200 || (code >= 400 && code < 500)) break;

    client.stop();   // stale connection, start fresh on retry
    Serial.print("Request failed (");
    Serial.print(code > 0 ? String(code) : HTTPClient::errorToString(code));
    Serial.println("), retrying...");
    delay(200);
  }

  return code;
}

// Message text inside an error reply. Groq sends {"error":{"message":"..."}},
// your own server sends {"error":"..."}.
String errorMessageOf(const String &response) {
  JsonDocument doc;
  if (deserializeJson(doc, response) != DeserializationError::Ok) return "";
  if (doc["error"]["message"].is<const char*>()) return String(doc["error"]["message"].as<const char*>());
  if (doc["error"].is<const char*>()) return String(doc["error"].as<const char*>());
  return "";
}

void printError(const char* stage, int code, const String &response) {
  Serial.print(stage);
  Serial.print(" error: ");
  if (code <= 0) {
    Serial.println(HTTPClient::errorToString(code));
    return;
  }
  Serial.print(code);
  String msg = errorMessageOf(response);
  if (msg.length() > 0) {
    Serial.print(" - ");
    Serial.print(msg);
  } else if (response.length() > 0) {
    Serial.print(" - ");
    Serial.print(response.substring(0, 200));
  }
  Serial.println();
}

// Big notice on the Serial Monitor and the OLED when a key has no allowance left
void limitBanner(const char* which, const char* oledText) {
  Serial.println();
  Serial.println("##################################################");
  Serial.printf ("#   API LIMIT: the %s key limit is finished\n", which);
  Serial.println("#   Open the web panel and enter a new key.");
  Serial.println("##################################################");
  faceAlert("API LIMIT", oledText, 30000);
}

// What kind of Groq speech-to-text error this is:
// "invalid" = key rejected, "limit" = day or hour allowance finished,
// "rate" = short burst limit (wait a moment), "other" = anything else.
String sttErrorKind(int code, const String &response) {
  if (code == 401 || code == 403) return "invalid";
  if (code == 429) {
    String msg = errorMessageOf(response);
    msg.toLowerCase();
    if (msg.indexOf("per day") >= 0 || msg.indexOf("per hour") >= 0 ||
        msg.indexOf("(tpd)") >= 0 || msg.indexOf("(rpd)") >= 0 ||
        msg.indexOf("(asd)") >= 0 || msg.indexOf("(ash)") >= 0 ||
        msg.indexOf("daily") >= 0 || msg.indexOf("quota") >= 0) {
      return "limit";
    }
    return "rate";
  }
  return "other";
}

// What MEEK says out loud for Groq (speech-to-text) errors
String errorSpeech(int code, const String &response) {
  if (code <= 0) {
    return "No internet connection, or the server did not respond.";
  }

  String kind = sttErrorKind(code, response);
  if (kind == "limit") {
    return "The speech key limit is finished. Please enter a new key in the control panel, or try again later.";
  }
  if (kind == "rate") {
    return "The API key limit was reached. Please wait a moment and try again.";
  }
  if (kind == "invalid") {
    return "The speech key is invalid or not allowed. Please enter a new key in the control panel.";
  }
  if (code == 413) {
    return "The recording is too large. Please speak for a shorter time.";
  }
  if (code == 400 || code == 404 || code == 422) {
    return "The request was rejected by the server. Please check the settings.";
  }
  if (code >= 500) {
    return "The AI server is busy right now. Please try again.";
  }
  return "Something went wrong. Please try again.";
}

// What MEEK says out loud for errors from your own AI server.
// The server sends a "code" such as api_limit when the chat key needs to be changed.
String chatErrorSpeech(int code, const String &response) {
  if (code <= 0) {
    return "No internet connection, or the AI server did not respond.";
  }

  JsonDocument doc;
  if (deserializeJson(doc, response) == DeserializationError::Ok) {
    String errCode = String((const char*)(doc["code"] | ""));
    if (errCode == "api_limit") {
      return "The chat key limit is finished. Please enter a new key in the control panel.";
    }
    if (errCode == "api_invalid") {
      return "The chat key is not valid. Please enter a new key in the control panel.";
    }
    if (errCode == "api_missing") {
      return "No chat key is set. Please enter one in the control panel.";
    }
  }

  if (code == 401 || code == 403) {
    return "The AI server rejected the app key. Please check the app key.";
  }
  if (code == 404 || code == 405) {
    return "The AI server address is wrong. Please check the URL.";
  }
  if (code == 400 || code == 422) {
    return "The AI server did not accept the request.";
  }
  if (code == 429) {
    return "The AI server is getting too many requests. Please wait a moment.";
  }
  if (code >= 500) {
    return "The AI server is busy or waking up. Please try again.";
  }
  return "Something went wrong with the AI server. Please try again.";
}

bool speak(const String &text);

// Speaks an error message with a sad face. Beeps if the voice server is down.
void speakOrBeep(const String &message) {
  faceEmotion("sad");
  faceState(UI_SPEAKING);
  bool ok = speak(message);
  faceState(UI_IDLE);
  if (!ok) {
    faceAlert("TTS ERROR", "Voice server not responding.", 6000);
    errorBeeps();
  }
}

// Speech-to-text failed: show and say why, and remember limit/invalid so the panel can show it
void handleSttError(int code, const String &response) {
  printError("Speech-to-text", code, response);
  String kind = sttErrorKind(code, response);
  if ((kind == "limit" || kind == "invalid") && kind != lastSttReported) {
    pendingStt = kind;
    pendingDetail = errorMessageOf(response).substring(0, 100);
  }
  if (kind == "limit") limitBanner("speech-to-text", "Speech key limit finished. Enter a new key in the panel.");
  else if (kind == "rate") faceAlert("API LIMIT", "Too many requests. Wait a moment and try again.", 6000);
  else if (kind == "invalid") faceAlert("KEY BAD", "Speech key is not valid. Enter a new key in the panel.", 20000);
  else if (code <= 0) faceAlert("NO NET", "No internet or Groq not reachable.", 6000);
  else faceAlert("STT ERROR", ("Speech-to-text error " + String(code)).c_str(), 6000);
  speakOrBeep(errorSpeech(code, response));
}

void handleChatError(int code, const String &response) {
  printError("MEEK", code, response);
  String errCode = "";
  JsonDocument d;
  if (deserializeJson(d, response) == DeserializationError::Ok) errCode = String((const char*)(d["code"] | ""));

  if (errCode == "api_limit") limitBanner("chat", "Chat key limit finished. Enter a new key in the panel.");
  else if (errCode == "api_invalid") faceAlert("KEY BAD", "Chat key is not valid. Enter a new key in the panel.", 20000);
  else if (errCode == "api_missing") faceAlert("NO KEY", "No chat key set. Open the panel and add one.", 20000);
  else if (code <= 0) faceAlert("SERVER", "AI server not reachable.", 6000);
  else if (code == 429) faceAlert("BUSY", "Too many requests. Wait a moment.", 5000);
  else faceAlert("AI ERROR", ("AI server error " + String(code)).c_str(), 6000);
  speakOrBeep(chatErrorSpeech(code, response));
}

bool transcribe(int samples, String &transcript) {
  size_t wavSize = WAV_HEADER_SIZE + (size_t)samples * 2;
  size_t prefixLen = sizeof(MULTIPART_PREFIX) - 1;
  size_t suffixLen = sizeof(MULTIPART_SUFFIX) - 1;

  writeWavHeader(samples * 2);

  uint8_t* body = wavStart - prefixLen;
  memcpy(body, MULTIPART_PREFIX, prefixLen);
  memcpy(wavStart + wavSize, MULTIPART_SUFFIX, suffixLen);

  String response;
  int code = httpPost(STT_URL, body, prefixLen + wavSize + suffixLen, MULTIPART_TYPE,
                      response, true, HTTP_TIMEOUT_MS);

  if (code != 200) {
    handleSttError(code, response);
    return false;
  }

  JsonDocument doc;
  if (deserializeJson(doc, response) != DeserializationError::Ok) {
    Serial.println("Speech-to-text error: invalid response");
    speakOrBeep("Sorry, I could not understand the server response.");
    return false;
  }

  // The key works: tell the server once (this clears "limit reached" in the panel)
  if (lastSttReported != "ok") {
    pendingStt = "ok";
    pendingDetail = "";
  }

  transcript = doc["text"] | "";
  transcript.trim();
  return true;
}

// Sends the speech-to-text key status to the server. Called from backgroundTasks while idle.
void reportStt() {
  if (pendingStt.length() == 0) return;
  if (WiFi.status() != WL_CONNECTED) return;

  JsonDocument d;
  d["stt"] = pendingStt;
  d["detail"] = pendingDetail;
  d["key_tail"] = sttKey.length() > 4 ? sttKey.substring(sttKey.length() - 4) : sttKey;
  String body;
  serializeJson(d, body);

  String response;
  int code = httpPost(REPORT_URL, (const uint8_t*)body.c_str(), body.length(),
                      "application/json", response, false, 15000);
  if (code == 200) {
    lastSttReported = pendingStt;
    pendingStt = "";
    Serial.println("Key status sent to the server.");
  } else if (code >= 400 && code < 500) {
    pendingStt = "";   // the server will not accept it, do not loop
  }
}

// ---------- Your AI server ----------
//
// Request (POST, JSON): { "message": "...", "session_id": "...", "user_id": "..." }
// The server keeps the conversation (10 minutes) and long-term memory itself, so no history is sent.
// It also switches the LED, fan and bulbs (the ESP8266 gets that from the server) and sets alarms.
//
// Response: { "response": "...", "actions": { "birthday": true|false, "emotion": "happy" ... } }

bool askMeek(const String &text, String &reply, bool &birthday, String &emotion) {
  JsonDocument request;
  request["message"] = text;
  request["session_id"] = DEVICE_ID;
  request["user_id"] = DEVICE_ID;

  String body;
  serializeJson(request, body);

  String response;
  int code = httpPost(API_URL, (const uint8_t*)body.c_str(), body.length(),
                      "application/json", response, false, API_TIMEOUT_MS);

  if (code != 200) {
    handleChatError(code, response);
    return false;
  }

  reply = "";
  birthday = false;
  emotion = "happy";
  JsonDocument result;
  if (deserializeJson(result, response) == DeserializationError::Ok) {
    const char* keys[] = {"response", "reply", "answer", "text", "message", "content"};
    for (size_t k = 0; k < sizeof(keys) / sizeof(keys[0]); k++) {
      if (result[keys[k]].is<const char*>()) {
        reply = result[keys[k]].as<const char*>();
        break;
      }
    }
    birthday = result["actions"]["birthday"] | false;
    emotion = String((const char*)(result["actions"]["emotion"] | "happy"));
  } else {
    reply = response;  // plain text response
  }
  reply.trim();
  return true;
}

// ---------- Voice output (jarvic-tts -> MAX98357A) ----------

void onPcm(MP3FrameInfo &info, int16_t *pcm, size_t len, void *ref) {
  if (!setSpeakerFormat(info.samprate, info.nChans)) return;
  mp3Rate = info.samprate;
  mp3Ch = info.nChans;
  mp3Samples += len;
  writePcm(pcm, len, info.nChans);
}

MP3DecoderHelix mp3(onPcm);

void playMp3(uint8_t* d, size_t n) {
  size_t off = 0;
  if (n > 10 && !memcmp(d, "ID3", 3)) {
    size_t tag = ((d[6] & 0x7F) << 21) | ((d[7] & 0x7F) << 14) | ((d[8] & 0x7F) << 7) | (d[9] & 0x7F);
    off = 10 + tag;
    if (off >= n) return;
  }

  mp3Samples = 0;
  mp3.begin();
  while (off < n) {
    size_t chunk = n - off < 512 ? n - off : 512;
    size_t written = mp3.write(d + off, chunk);
    off += written > 0 ? written : chunk;
  }
  mp3.end();
  Serial.printf("MP3: %u samples, %d Hz, %d ch\n", (unsigned)mp3Samples, mp3Rate, mp3Ch);
}

void playWav(uint8_t* d, size_t n) {
  int channels = 1, rate = 16000, bits = 16;
  size_t p = 12;

  while (p + 8 <= n) {
    uint32_t size;
    memcpy(&size, d + p + 4, 4);

    if (!memcmp(d + p, "fmt ", 4) && p + 24 <= n) {
      uint16_t c, b;
      uint32_t r;
      memcpy(&c, d + p + 10, 2);
      memcpy(&r, d + p + 12, 4);
      memcpy(&b, d + p + 22, 2);
      channels = c;
      rate = r;
      bits = b;
    } else if (!memcmp(d + p, "data", 4)) {
      size_t start = p + 8;
      size_t avail = n - start;
      if (size > avail) size = avail;
      if (bits != 16) {
        Serial.println("TTS error: WAV must be 16-bit");
        return;
      }
      if (!setSpeakerFormat(rate, channels)) return;
      writePcm((const int16_t*)(d + start), size / 2, channels);
      return;
    }
    p += 8 + size + (size & 1);
  }
  Serial.println("TTS error: invalid WAV");
}

bool playAudio(uint8_t* d, size_t n) {
  if (n < 64) {
    Serial.println("TTS error: empty audio");
    return false;
  }

  Serial.printf("TTS: got %u bytes, header %02X %02X %02X %02X\n",
                (unsigned)n, d[0], d[1], d[2], d[3]);

  if (!memcmp(d, "RIFF", 4)) {
    playWav(d, n);
  } else if (!memcmp(d, "ID3", 3) || (d[0] == 0xFF && (d[1] & 0xE0) == 0xE0)) {
    playMp3(d, n);
  } else {
    Serial.println("TTS error: unknown format, first bytes:");
    for (size_t i = 0; i < n && i < 120; i++) Serial.write(d[i]);
    Serial.println();
    return false;
  }

  delay(80);
  return true;
}

String urlEncode(const String &s) {
  const char* hex = "0123456789ABCDEF";
  String out;
  for (size_t i = 0; i < s.length(); i++) {
    uint8_t c = s[i];
    if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      out += (char)c;
    } else {
      out += '%';
      out += hex[c >> 4];
      out += hex[c & 15];
    }
  }
  return out;
}

uint32_t nextCodepoint(const String &s, size_t &i) {
  uint8_t c = s[i];
  if (c < 0x80) { i += 1; return c; }
  if ((c & 0xE0) == 0xC0 && i + 1 < s.length()) {
    uint32_t cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F);
    i += 2;
    return cp;
  }
  if ((c & 0xF0) == 0xE0 && i + 2 < s.length()) {
    uint32_t cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
    i += 3;
    return cp;
  }
  i += 1;
  return 0xFFFD;
}

// Language code from the script of the reply. Latin text uses "en".
String pickLang(const String &t) {
  int kana = 0, hangul = 0, han = 0, deva = 0, beng = 0, guru = 0;
  int taml = 0, telu = 0, thai = 0, cyr = 0, arab = 0;

  size_t i = 0;
  while (i < t.length()) {
    uint32_t cp = nextCodepoint(t, i);
    if (cp >= 0x3040 && cp <= 0x30FF) kana++;
    else if (cp >= 0xAC00 && cp <= 0xD7AF) hangul++;
    else if (cp >= 0x4E00 && cp <= 0x9FFF) han++;
    else if (cp >= 0x0900 && cp <= 0x097F) deva++;
    else if (cp >= 0x0980 && cp <= 0x09FF) beng++;
    else if (cp >= 0x0A00 && cp <= 0x0A7F) guru++;
    else if (cp >= 0x0B80 && cp <= 0x0BFF) taml++;
    else if (cp >= 0x0C00 && cp <= 0x0C7F) telu++;
    else if (cp >= 0x0E00 && cp <= 0x0E7F) thai++;
    else if (cp >= 0x0400 && cp <= 0x04FF) cyr++;
    else if (cp >= 0x0600 && cp <= 0x06FF) arab++;
  }

  if (kana > 0) return "ja";
  if (hangul > 0) return "ko";
  if (han > 0) return "zh-CN";
  if (deva > 0) {
    // Hindi uses है / नहीं, Nepali uses छ / हो / होइन
    bool hindi = t.indexOf("\xE0\xA4\xB9\xE0\xA5\x88") >= 0 ||
                 t.indexOf("\xE0\xA4\xA8\xE0\xA4\xB9\xE0\xA5\x80\xE0\xA4\x82") >= 0;
    return hindi ? "hi" : "ne";
  }
  if (beng > 0) return "bn";
  if (guru > 0) return "pa";
  if (taml > 0) return "ta";
  if (telu > 0) return "te";
  if (thai > 0) return "th";
  if (cyr > 0) return "ru";
  if (arab > 0) return "ar";
  return "en";
}

bool endsSentence(const String &s, size_t k) {
  char c = s[k - 1];
  if (c == '.' || c == '!' || c == '?' || c == '\n') return true;
  if (k >= 3) {
    uint8_t a = s[k - 3], b = s[k - 2], d = s[k - 1];
    if (a == 0xE0 && b == 0xA5 && d == 0xA4) return true;                 // danda
    if (a == 0xE3 && b == 0x80 && d == 0x82) return true;                 // 。
    if (a == 0xEF && b == 0xBC && (d == 0x81 || d == 0x9F)) return true;  // ！ ？
  }
  return false;
}

String nextChunk(const String &text, size_t &pos, size_t maxBytes) {
  size_t n = text.length();
  while (pos < n && (text[pos] == ' ' || text[pos] == '\n')) pos++;
  if (pos >= n) return "";

  size_t end = pos + maxBytes;
  if (end >= n) {
    String s = text.substring(pos);
    pos = n;
    return s;
  }

  while (end > pos && (((uint8_t)text[end]) & 0xC0) == 0x80) end--;

  size_t cut = 0;
  for (size_t k = end; k > pos; k--) {
    if (endsSentence(text, k)) { cut = k; break; }
  }
  if (cut == 0) {
    for (size_t k = end; k > pos; k--) {
      if (text[k - 1] == ' ') { cut = k; break; }
    }
  }
  if (cut == 0) cut = end;

  String s = text.substring(pos, cut);
  pos = cut;
  return s;
}

int ttsRequest(const String &chunk, const String &lang, BufSink &sink) {
  String url = String(TTS_URL) + "?text=" + urlEncode(chunk);
  if (lang.length() > 0) url += "&lang=" + lang;

  int code = HTTPC_ERROR_CONNECTION_LOST;

  for (int attempt = 0; attempt < 2; attempt++) {
    prepareApp(url);
    sink.len = 0;

    if (!http.begin(appClient, url)) return HTTPC_ERROR_CONNECTION_REFUSED;

    http.setConnectTimeout(HTTP_CONNECT_TIMEOUT_MS);
    http.setTimeout(TTS_TIMEOUT_MS);

    code = http.GET();
    if (code == 200) {
      http.writeToStream(&sink);
    } else if (code > 0) {
      Serial.println(http.getString().substring(0, 200));
    }
    http.end();

    if (code > 0) break;   // got an HTTP answer
    appClient.stop();      // stale connection, retry once on a fresh one
  }
  return code;
}

// Speaks the text. Returns false if no audio could be played.
bool speak(const String &text) {
  if (!ensureWiFi()) return false;

  String lang = TTS_SEND_LANG ? pickLang(text) : String();
  size_t pos = 0;
  bool spoke = false;
  unsigned long t0 = millis();

  while (true) {
    String chunk = nextChunk(text, pos, spoke ? TTS_CHUNK_BYTES : TTS_FIRST_CHUNK_BYTES);
    chunk.trim();
    if (chunk.length() == 0) break;

    // Recording buffer is free after STT, so reuse it for the audio
    BufSink sink(wavStart, MAX_SAMPLES * 2);
    int code = ttsRequest(chunk, lang, sink);

    if (code != 200 && lang.length() > 0) {
      Serial.printf("TTS: %d with lang, retrying without lang\n", code);
      code = ttsRequest(chunk, "", sink);
    }

    if (code != 200) {
      Serial.printf("TTS error: %d\n", code);
      return spoke;
    }

    if (!spoke) Serial.printf("TTS first audio ready in %lu ms\n", millis() - t0);

    if (!playAudio(sink.out, sink.len)) return spoke;
    spoke = true;
  }
  return spoke;
}

// Speaks with the matching face. Shows a notice and beeps if the voice server is down.
bool speakReply(const String &text, const String &emotion) {
  faceEmotion(emotion);
  faceState(UI_SPEAKING);
  bool ok = speak(text);
  faceState(UI_IDLE);
  if (!ok) {
    faceAlert("TTS ERROR", "Voice server not responding.", 6000);
    errorBeeps();
  }
  return ok;
}

// ---------- Keep servers awake ----------

void pingUrl(const char* url) {
  prepareApp(String(url));
  if (http.begin(appClient, url)) {
    http.setConnectTimeout(HTTP_CONNECT_TIMEOUT_MS);
    http.setTimeout(TTS_TIMEOUT_MS);
    int code = http.GET();
    Serial.printf("Ping %s -> %d\n", url, code);
    http.end();
    if (code <= 0) appClient.stop();
  }
}

void pingServers() {
  if (!ensureWiFi()) return;
  Serial.println("Waking servers...");
  pingUrl(API_WAKE_URL);
  pingUrl(TTS_HEALTH_URL);
  lastPing = millis();
}

// ---------- Alarms and web panel settings ----------

// Birthday: tune, then MEEK says the greeting out loud
void birthdayCelebration(const String &label) {
  faceEmotion("loving");
  faceState(UI_SPEAKING);
  playBirthdayTune();
#if BIRTHDAY_SPEAK
  String msg = "Happy birthday";
  if (label.length() > 0) msg += " " + label;
  msg += "!";
  speak(msg);
#endif
  faceState(UI_IDLE);
}

// Alarm: buzzer beeps, OLED notice, then MEEK says the name out loud
void alarmRing(const String &label) {
  Serial.println("ALARM: " + label);
  faceAlert("ALARM", label.length() > 0 ? label.c_str() : "Time is up!", 10000);
  for (int round = 0; round < 4; round++) {
    for (int k = 0; k < 3; k++) {
      ledcWriteTone(BUZZER_PIN, 1800);
      delay(150);
      ledcWriteTone(BUZZER_PIN, 0);
      delay(100);
    }
    delay(400);
  }
  faceClearAlert();
  String msg = label.length() > 0 ? "Alarm. " + label : String("Your alarm is ringing.");
  faceEmotion("excited");
  faceState(UI_SPEAKING);
  speak(msg);
  faceState(UI_IDLE);
}

void parseAlarms(const String &json) {
  alarmCount = 0;
  JsonDocument d;
  if (deserializeJson(d, json) != DeserializationError::Ok) return;

  for (JsonObject a : d.as<JsonArray>()) {
    if (alarmCount >= MAX_ALARMS) break;
    Alarm &x = alarms[alarmCount];
    const char* dateStr = a["date"] | "";
    const char* timeStr = a["time"] | "";
    if (sscanf(dateStr, "%d-%d-%d", &x.year, &x.month, &x.day) != 3) continue;
    if (sscanf(timeStr, "%d:%d", &x.hour, &x.minute) != 2) continue;
    x.yearly = a["yearly"] | true;
    x.birthday = strcmp(a["kind"] | "birthday", "alarm") != 0;
    x.label = String((const char*)(a["label"] | ""));
    alarmCount++;
  }
  Serial.printf("Alarms loaded: %d\n", alarmCount);
}

// Checks once per second whether an alarm is due
void checkAlarms() {
  static unsigned long last = 0;
  if (millis() - last < 1000) return;
  last = millis();
  if (alarmCount == 0) return;

  struct tm t;
  if (!getLocalTime(&t, 0)) return;
  if (t.tm_year + 1900 < 2024) return;   // clock is not synced yet

  uint32_t minuteKey = (uint32_t)(time(nullptr) / 60);
  if (minuteKey == lastFiredMinute) return;

  for (int i = 0; i < alarmCount; i++) {
    Alarm &a = alarms[i];
    if (a.hour != t.tm_hour || a.minute != t.tm_min) continue;
    bool dayOk = a.month == t.tm_mon + 1 && a.day == t.tm_mday;
    bool dateOk = a.yearly ? dayOk : (dayOk && a.year == t.tm_year + 1900);
    if (dateOk) {
      lastFiredMinute = minuteKey;
      if (a.birthday) birthdayCelebration(a.label);
      else alarmRing(a.label);
      return;
    }
  }
}

void applyConfig(JsonDocument &doc) {
  // "Play now" button in the web panel
  uint32_t seq = doc["test_seq"].as<uint32_t>();
  bool playNow = false;
  if (!testSeqKnown) {
    testSeq = seq;                 // first sync: remember it, do not play
    testSeqKnown = true;
    prefs.putULong("tseq", testSeq);
  } else if (seq > testSeq) {
    testSeq = seq;
    prefs.putULong("tseq", testSeq);
    playNow = true;
  }

  bool configured = doc["configured"] | false;

  // The key from the panel is used when the panel has saved settings, or when this board has no key yet.
  // (If the server lost its settings after a restart, the board keeps the key it already has.)
  const char* key = doc["stt_key"] | "";
  if ((configured || sttKey.length() < 10) && strlen(key) > 10 && sttKey != key) {
    sttKey = key;
    prefs.putString("stt", sttKey);
    lastSttReported = "";          // new key: report its status again
    pendingStt = "";
    sttClient.stop();
    Serial.println("Speech-to-text key updated.");
  }

  if (configured) {
    int tz = doc["tz_offset_min"] | tzOffsetMin;
    if (tz != tzOffsetMin) {
      tzOffsetMin = tz;
      prefs.putInt("tz", tzOffsetMin);
      configTime((long)tzOffsetMin * 60, 0, "pool.ntp.org", "time.google.com");
      Serial.println("Time zone updated.");
    }

    if (doc["alarms"].is<JsonArray>()) {
      String json;
      serializeJson(doc["alarms"], json);
      if (json != savedAlarmsJson) {
        savedAlarmsJson = json;
        prefs.putString("alarms", savedAlarmsJson);
        parseAlarms(savedAlarmsJson);
      }
    }
  }

  if (playNow) birthdayCelebration("");

  // WiFi last, because switching networks briefly drops the connection
  if (configured) {
    String ssid = String((const char*)(doc["wifi_ssid"] | ""));
    String pass = String((const char*)(doc["wifi_pass"] | ""));
    uint32_t wifiVersion = doc["wifi_version"].as<uint32_t>();
    if (ssid.length() > 0 && (ssid != wifiSsid || pass != wifiPass) &&
        wifiVersion != failedWifiVersion) {
      applyWifi(ssid, pass, wifiVersion);
    }
  }
}

void syncConfig() {
  lastCfg = millis();
  if (WiFi.status() != WL_CONNECTED) return;   // the main loop reconnects when needed

  String url = String(CONFIG_URL) + "?ssid=" + urlEncode(WiFi.SSID()) +
               "&ip=" + WiFi.localIP().toString() + "&rssi=" + String(WiFi.RSSI()) +
               "&werr=" + urlEncode(panelWifiErr);
  prepareApp(url);
  if (!http.begin(appClient, url)) return;

  http.setConnectTimeout(HTTP_CONNECT_TIMEOUT_MS);
  http.setTimeout(15000);
  if (strlen(APP_KEY) > 0) http.addHeader("x-api-key", APP_KEY);

  int code = http.GET();
  String body;
  if (code == 200) body = http.getString();
  http.end();
  if (code <= 0) appClient.stop();

  if (code != 200) {
    Serial.printf("Settings sync -> %d\n", code);
    return;
  }

  JsonDocument doc;
  if (deserializeJson(doc, body) != DeserializationError::Ok) {
    Serial.println("Settings sync: the server sent invalid JSON.");
    return;
  }
  applyConfig(doc);
}

void backgroundTasks() {
  static unsigned long lastReportTry = 0;
  unsigned long now = millis();
  if (WiFi.status() != WL_CONNECTED) ensureWiFi();
  if (now - lastPing > KEEPALIVE_MS) pingServers();
  if (now - lastCfg > CONFIG_POLL_MS) syncConfig();
  if (pendingStt.length() > 0 && now - lastReportTry > REPORT_RETRY_MS) {
    lastReportTry = now;
    reportStt();
  }
  checkAlarms();
}

// ---------- Main flow ----------

void processRecording(int samples) {
  unsigned long started = millis();
  faceState(UI_THINKING);

  String transcript;
  if (!transcribe(samples, transcript)) return;
  unsigned long tStt = millis();
  Serial.printf("[time] speech-to-text: %lu ms\n", tStt - started);

  if (transcript.length() == 0) {
    Serial.println("No speech recognized.");
    return;
  }

  Serial.println("\n========== YOU SAID ==========");
  Serial.println(transcript);

  String reply, emotion;
  bool birthday = false;
  if (!askMeek(transcript, reply, birthday, emotion)) return;
  faceClearAlert();   // a good answer means the keys work again
  unsigned long tAi = millis();
  Serial.printf("[time] AI server: %lu ms\n", tAi - tStt);

  Serial.println("========== MEEK ==========");
  Serial.println(reply.length() > 0 ? reply : "(empty response)");
  Serial.println("==========================");

  if (reply.length() > 0) speakReply(reply, emotion);

  if (birthday) {   // asked by voice: "play happy birthday"
    faceEmotion("loving");
    faceState(UI_SPEAKING);
    playBirthdayTune();
    faceState(UI_IDLE);
  }

  Serial.printf("[time] total: %lu ms\n", millis() - started);
  lastPing = millis();   // servers were just used, so they are awake
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\nMEEK ESP32-S3 Voice Assistant");

  faceBegin();   // OLED first, so every later error can be shown on the screen
  faceAlert("MEEK", "Starting up...", 2500);

  if (!psramFound()) fatal("PSRAM not detected. Restarting...");

  audioBuffer = (uint8_t*)heap_caps_malloc(BUFFER_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!audioBuffer) fatal("Audio buffer allocation failed. Restarting...");
  wavStart = audioBuffer + PREFIX_ROOM;
  audio = (int16_t*)(wavStart + WAV_HEADER_SIZE);

  pinMode(WIRE_OUT_PIN, OUTPUT);
  digitalWrite(WIRE_OUT_PIN, LOW);
  pinMode(WIRE_IN_PIN, INPUT_PULLUP);
  wireRaw = wireState = (digitalRead(WIRE_IN_PIN) == LOW);

  loadSettings();
  parseAlarms(savedAlarmsJson);

  WiFi.persistent(false);      // no flash write on every begin()
  WiFi.onEvent(onWifiEvent);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  sttClient.setInsecure();
  appClient.setInsecure();
  http.setReuse(true);
  while (!ensureWiFi()) delay(1000);

  // Clock for the alarms
  configTime((long)tzOffsetMin * 60, 0, "pool.ntp.org", "time.google.com");

  initBuzzer();
  initMicrophone();
  initSpeaker();
  pingServers();
  syncConfig();

  faceState(UI_IDLE);
  Serial.println("Ready. Connect GPIO 8 and GPIO 9 to speak.");
}

void loop() {
  faceState(UI_IDLE);
  waitForWire();
  Serial.println("\nListening...");
  faceState(UI_LISTENING);

  int peak = 0;
  int samples = recordWhileConnected(peak);
  Serial.printf("Recorded %d ms\n", samples * 1000 / SAMPLE_RATE);

  if (samples < SAMPLE_RATE * MIN_RECORD_MS / 1000) {
    Serial.println("Recording too short.");
    return;
  }

  if (peak < MIN_PEAK) {
    Serial.println("Silence detected.");
    return;
  }

  samples = trimSilence(samples, peak);
  Serial.printf("After trim: %d ms\n", samples * 1000 / SAMPLE_RATE);

  normalizeAudio(samples, peak);
  processRecording(samples);
  Serial.println("\nWaiting for wire connection...");
}