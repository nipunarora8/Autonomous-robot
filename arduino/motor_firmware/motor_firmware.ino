#include <Servo.h>

Servo leftMotor;
Servo rightMotor;

void setup() {
  Serial.begin(115200);
  leftMotor.attach(9);
  rightMotor.attach(10);
  stopMotors();
  // Reduce the wait time for numbers to 10ms for instant response
  Serial.setTimeout(10);
}

void stopMotors() {
  leftMotor.write(90);
  rightMotor.write(90);
}

void loop() {
  if (Serial.available() > 0) {
    // Look at the first character
    char c = Serial.peek();

    if (c == 'L' || c == 'R') {
      char motor = Serial.read();  // Actually consume the 'L' or 'R'
      int val = Serial.parseInt(); // Get the number
      if (motor == 'L')
        leftMotor.write(val);
      else
        rightMotor.write(val);
    } else if (c == 'S') {
      Serial.read(); // Consume 'S'
      stopMotors();
    } else {
      // It's a newline, space, or garbage - throw it away!
      Serial.read();
    }
  }
}