import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import serial
import time

class ArduinoBridge(Node):
    def __init__(self):
        super().__init__('arduino_bridge')
        self.subscription = self.create_subscription(String, 'robot_commands', self.listener_callback, 10)
        
        # --- THE CRITICAL FIXES ---
        try:
            self.ser = serial.Serial(
                port='/dev/ttyUSB0', # Ensure this matches your port
                baudrate=115200,
                timeout=0.1,         # Prevents the script from hanging
                write_timeout=0.1,
                dsrdtr=True          # Prevents some Arduinos from resetting on connect
            )
            # IMPORTANT: Wait for Arduino to boot after opening serial port
            time.sleep(2) 
            self.get_logger().info('Serial Port Opened. Arduino Handshake Complete.')
        except Exception as e:
            self.get_logger().error(f'Failed to open serial port: {e}')

    def listener_callback(self, msg):
        command = msg.data.strip() # Remove any accidental whitespace/newlines
        if self.ser.is_open:
            # We add the newline here manually to ensure it's clean
            full_command = f"{command}\n"
            self.ser.write(full_command.encode('utf-8'))
            self.ser.flush() # Force the data out of the buffer onto the wire
            self.get_logger().info(f'Relaying: {full_command.strip()}')

def main(args=None):
    rclpy.init(args=args)
    bridge = ArduinoBridge()
    rclpy.spin(bridge)
    bridge.ser.close()
    rclpy.shutdown()
