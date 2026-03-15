import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np

class PiCamera(Node):
    def __init__(self):
        super().__init__('pi_camera')
        # Publish directly to the compressed topic
        self.publisher_ = self.create_publisher(CompressedImage, '/image_raw/compressed', 10)
        
        # GStreamer pipeline for Raspberry Pi 5 (libcamera interface)
        gstreamer_pipeline = (
            "libcamerasrc ! "
            "video/x-raw, width=1920, height=1080, framerate=15/1 ! "
            "videoconvert ! appsink drop=true sync=false"
        )
        self.get_logger().info(f"Opening camera with: {gstreamer_pipeline}")
        
        # Initialize OpenCV with the GStreamer backend
        self.cap = cv2.VideoCapture(gstreamer_pipeline, cv2.CAP_GSTREAMER)
        
        if not self.cap.isOpened():
            self.get_logger().error("FAILED to open camera. OpenCV might not have GStreamer support, or the camera is busy!")
        else:
            self.get_logger().info("Camera opened successfully!")
            
        # Run at 10 Hz (0.1 seconds)
        self.timer = self.create_timer(0.1, self.timer_callback)
        self.get_logger().info("Python Camera Node Started! Broadcasting to Mac...")

    def timer_callback(self):
        if not self.cap.isOpened():
            return
            
        ret, frame = self.cap.read()
        if ret:
            # Compress the frame to JPEG (80% quality is a good balance for AI/Wi-Fi)
            success, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if success:
                # Package it as a ROS 2 CompressedImage message
                msg = CompressedImage()
                msg.format = "jpeg"
                msg.data = buffer.tobytes() 
                self.publisher_.publish(msg)
        else:
            self.get_logger().warn("Failed to grab frame. Camera might be disconnected.", once=True)

def main(args=None):
    rclpy.init(args=args)
    node = PiCamera()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(node, 'cap'):
            node.cap.release()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
