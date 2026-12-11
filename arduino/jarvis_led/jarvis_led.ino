// JARVIS status LED
//
// Receives one state per line from the Jetson over USB serial
// (115200 baud), e.g. "THINK\n", and shows it on the LED:
//
//   OFF     LED off
//   SLEEP   red         (waiting for the wake word)
//   IDLE    cyan        (always-listen mode, waiting)
//   LISTEN  green       (recording your voice)
//   THINK   amber       (Whisper, LLM, commands)  smooth on/off pulse
//   TALK    blue-white  (speaking)                smooth on/off pulse
//
// Colours reach full brightness; THINK and TALK are animated, the
// others are steady. Every state stays on
// for at least MIN_SHOW_MS, so short states (like THINK when
// background noise is ignored) are still visible. Nothing uses
// delay() after startup, so commands are read immediately.
//
// Pick your hardware in LED_TYPE below.

// ---------------------------------------------------------------
// Settings
// ---------------------------------------------------------------

#define LED_SINGLE   1   // one plain LED (brightness patterns only)
#define LED_RGB      2   // one RGB LED, 3 PWM pins
#define LED_NEOPIXEL 3   // WS2812 / NeoPixel strip or ring

#define LED_TYPE LED_RGB

// Set to 1 to reply "OK <STATE>" to each command (for the Serial
// Monitor). Keep 0 in normal use: JARVIS never reads the replies.
#define DEBUG_ECHO 0

const long BAUD = 115200;

// Minimum time each state stays visible, in milliseconds.
const unsigned long MIN_SHOW_MS = 400;

// LED_SINGLE: a PWM pin (Uno: 3, 5, 6, 9, 10, 11).
const uint8_t LED_PIN = 9;

// LED_RGB: three PWM pins.
const uint8_t RED_PIN = 9;
const uint8_t GREEN_PIN = 10;
const uint8_t BLUE_PIN = 11;
// true if the RGB LED's common leg goes to 5V instead of GND.
const bool COMMON_ANODE = false;

// LED_NEOPIXEL: data pin, number of LEDs, max brightness (0-255).
// Needs the "Adafruit NeoPixel" library (Library Manager).
const uint8_t PIXEL_PIN = 6;
const uint16_t PIXEL_COUNT = 12;
const uint8_t PIXEL_BRIGHTNESS = 80;

// ---------------------------------------------------------------

#if LED_TYPE == LED_NEOPIXEL
#include <Adafruit_NeoPixel.h>
Adafruit_NeoPixel pixels(PIXEL_COUNT, PIXEL_PIN, NEO_GRB + NEO_KHZ800);
#endif

enum State { S_OFF, S_SLEEP, S_IDLE, S_LISTEN, S_THINK, S_TALK };

const char *STATE_NAMES[] = {
  "OFF", "SLEEP", "IDLE", "LISTEN", "THINK", "TALK"
};
const uint8_t STATE_COUNT = 6;

State current = S_OFF;
State pending = S_OFF;
bool hasPending = false;
unsigned long stateStart = 0;

// Serial line buffer.
char lineBuf[16];
uint8_t lineLen = 0;
bool lineTooLong = false;

unsigned long lastFrame = 0;
const unsigned long FRAME_MS = 15;

// THINK and TALK: one full fade on and off, in milliseconds.
const unsigned long THINK_PERIOD_MS = 900;
const unsigned long TALK_PERIOD_MS = 900;

// ---------------------------------------------------------------
// Output
// ---------------------------------------------------------------

// Perceived brightness is closer to linear with a squared level.
uint8_t gammaLevel(float level) {
  if (level < 0.0) level = 0.0;
  if (level > 1.0) level = 1.0;
  return (uint8_t)(level * level * 255.0 + 0.5);
}

void writePwm(uint8_t pin, uint8_t value) {
#if LED_TYPE == LED_RGB
  if (COMMON_ANODE) value = 255 - value;
#endif
  analogWrite(pin, value);
}

// Shows one colour on the whole LED/strip at the given level (0-1).
void showColor(uint8_t r, uint8_t g, uint8_t b, float level) {
  uint8_t v = gammaLevel(level);

#if LED_TYPE == LED_SINGLE
  (void)r; (void)g; (void)b;
  analogWrite(LED_PIN, v);

#elif LED_TYPE == LED_RGB
  writePwm(RED_PIN, (uint16_t)r * v / 255);
  writePwm(GREEN_PIN, (uint16_t)g * v / 255);
  writePwm(BLUE_PIN, (uint16_t)b * v / 255);

#elif LED_TYPE == LED_NEOPIXEL
  uint32_t c = pixels.Color(
    (uint16_t)r * v / 255,
    (uint16_t)g * v / 255,
    (uint16_t)b * v / 255
  );
  pixels.fill(c, 0, PIXEL_COUNT);
  pixels.show();
#endif
}

// 0 -> 1 -> 0 over periodMs, smooth (starts at 0).
float pulse(unsigned long t, unsigned long periodMs) {
  float phase = (float)(t % periodMs) / (float)periodMs;
  return (1.0 - cos(phase * 2.0 * PI)) / 2.0;
}

// ---------------------------------------------------------------
// States
// ---------------------------------------------------------------

void enterState(State s) {
  current = s;
  hasPending = false;
  stateStart = millis();

  // Draw the first frame right away.
  lastFrame = 0;
}

// Switches now, or once the current state has been visible for
// MIN_SHOW_MS. If several commands arrive meanwhile, the latest wins.
void requestState(State s) {
  if (s == current) {
    hasPending = false;
    return;
  }

  if (millis() - stateStart >= MIN_SHOW_MS) {
    enterState(s);
  } else {
    pending = s;
    hasPending = true;
  }
}

void render() {
  unsigned long now = millis();

  switch (current) {
    case S_OFF:    showColor(0, 0, 0, 0.0);         break;
    case S_SLEEP:  showColor(255, 0, 0, 1.0);       break;
    case S_IDLE:   showColor(0, 180, 255, 1.0);     break;
    case S_LISTEN: showColor(0, 255, 80, 1.0);      break;

    case S_THINK:
      // Fades fully on and off. Starts at full so even a short
      // THINK is visible.
      showColor(255, 120, 0,
                pulse(now - stateStart + THINK_PERIOD_MS / 2,
                      THINK_PERIOD_MS));
      break;

    case S_TALK:
      // Same smooth fade as THINK, starting at full.
      showColor(120, 200, 255,
                pulse(now - stateStart + TALK_PERIOD_MS / 2,
                      TALK_PERIOD_MS));
      break;
  }
}

// ---------------------------------------------------------------
// Serial
// ---------------------------------------------------------------

void handleCommand(const char *cmd) {
  for (uint8_t i = 0; i < STATE_COUNT; i++) {
    if (strcmp(cmd, STATE_NAMES[i]) == 0) {
      requestState((State)i);
#if DEBUG_ECHO
      Serial.print("OK ");
      Serial.println(cmd);
#endif
      return;
    }
  }

#if DEBUG_ECHO
  Serial.print("UNKNOWN ");
  Serial.println(cmd);
#endif
}

// Reads whole lines without blocking. Ignores '\r', spaces and
// case, so "think\r\n" works as well as "THINK\n".
void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\n' || c == '\r') {
      if (lineLen > 0 && !lineTooLong) {
        lineBuf[lineLen] = '\0';
        handleCommand(lineBuf);
      }
      lineLen = 0;
      lineTooLong = false;
      continue;
    }

    if (c == ' ' || c == '\t') continue;

    if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = toupper(c);
    } else {
      lineTooLong = true;
    }
  }
}

// ---------------------------------------------------------------

void setup() {
  Serial.begin(BAUD);

#if LED_TYPE == LED_SINGLE
  pinMode(LED_PIN, OUTPUT);
#elif LED_TYPE == LED_RGB
  pinMode(RED_PIN, OUTPUT);
  pinMode(GREEN_PIN, OUTPUT);
  pinMode(BLUE_PIN, OUTPUT);
#elif LED_TYPE == LED_NEOPIXEL
  pixels.begin();
  pixels.setBrightness(PIXEL_BRIGHTNESS);
  pixels.clear();
  pixels.show();
#endif

  // Short flash so you can see the board started.
  showColor(0, 180, 255, 1.0);
  delay(200);

  enterState(S_OFF);
}

void loop() {
  readSerial();

  if (hasPending && millis() - stateStart >= MIN_SHOW_MS) {
    enterState(pending);
  }

  unsigned long now = millis();
  if (lastFrame == 0 || now - lastFrame >= FRAME_MS) {
    lastFrame = now == 0 ? 1 : now;
    render();
  }
}
