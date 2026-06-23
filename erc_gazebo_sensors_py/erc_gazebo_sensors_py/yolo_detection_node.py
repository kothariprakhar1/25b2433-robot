python3 << 'EOF'
import os
path = os.path.expanduser("~/ros2_ws/src/sensors_and_perception/src/erc_gazebo_sensors_py/erc_gazebo_sensors_py/yolo_detection_node.py")

node_code = """import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO

class YoloDetectorNode(Node):
    def __init__(self):
        super().__init__('yolo_detector_node')
        
        # Subscribers and Publishers
        self.img_sub = self.create_subscription(Image, '/camera/image', self.image_callback, 10)
        self.depth_sub = self.create_subscription(Image, '/depth_camera/image', self.depth_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        
        self.bridge = CvBridge()
        self.model = YOLO('yolov8s.pt')
        
        # State tracking variables
        self.depth_image = None
        self.target_object = ""
        self.status = "WAITING FOR TARGET"
        self.current_distance = 0.0
        self.fps = 0.0
        
        # CRITICAL FIX: Lock state when goal is reached to prevent shaking/rotating
        self.mission_accomplished = False
        
        # Get target item interactively
        self.target_object = input("Enter target object to track (e.g., fire hydrant, bottle): ").strip().lower()
        self.status = f"SEARCHING FOR {self.target_object.upper()}"

    def depth_callback(self, msg):
        self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')

    def image_callback(self, msg):
        start_time = cv2.getTickCount()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h, w, _ = frame.shape
        
        twist = Twist()

        # If we already reached the target, remain perfectly still and do not run YOLO/Search logic
        if self.mission_accomplished:
            self.status = "MISSION ACCOMPLISHED! PERMANENT STOP"
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)
            self.render_and_show(frame, start_time)
            return

        # Run inference
        results = self.model(frame, verbose=False)
        detections = results[0].boxes
        
        target_found = False
        target_box = None
        
        for box in detections:
            class_id = int(box.cls[0])
            label = self.model.names[class_id].lower()
            conf = float(box.conf[0])
            
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            cv2.rectangle(frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
            
            if label == self.target_object or self.target_object in label:
                target_found = True
                target_box = xyxy

        if target_found and target_box is not None:
            cx = int((target_box[0] + target_box[2]) / 2)
            cy = int((target_box[1] + target_box[3]) / 2)
            error_x = cx - (w / 2)
            
            if self.depth_image is not None:
                cy_clamped = max(0, min(cy, h - 1))
                cx_clamped = max(0, min(cx, w - 1))
                dist = self.depth_image[cy_clamped, cx_clamped]
                
                if not np.isnan(dist) and not np.isinf(dist):
                    self.current_distance = dist
            
            self.status = f"TRACKING (Dist: {self.current_distance:.2f}m)"
            
            # If within 0.8 meters, trigger the permanent lock
            if 0.1 < self.current_distance <= 0.8:
                self.mission_accomplished = True
                twist.linear.x = 0.0
                twist.angular.z = 0.0
            else:
                # Smooth out steering: reduced gain from 300 to 400 for stability
                twist.angular.z = -float(error_x) / 400.0
                twist.linear.x = 0.15
        else:
            self.status = f"SEARCHING (Rotating for {self.target_object})"
            twist.linear.x = 0.0
            twist.angular.z = 0.25
            self.current_distance = 0.0

        self.cmd_pub.publish(twist)
        self.render_and_show(frame, start_time)

    def render_and_show(self, frame, start_time):
        end_time = cv2.getTickCount()
        self.fps = cv2.getTickFrequency() / (end_time - start_time)
        combined_view = self.draw_dashboard(frame)
        cv2.imshow("YOLOv8 Autonomous Tracking Dashboard", combined_view)
        cv2.waitKey(1)

    def draw_dashboard(self, frame):
        h, w, c = frame.shape
        dashboard = np.zeros((h, 300, 3), dtype=np.uint8)
        
        cv2.putText(dashboard, "MISSION PANEL", (20, 40), cv2.FONT_HERSHEY_TRIPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(dashboard, f"FPS: {self.fps:.1f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(dashboard, f"STATUS: {self.status}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
        cv2.putText(dashboard, f"Target: {self.target_object}", (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 1)
        cv2.putText(dashboard, f"Distance: {self.current_distance:.2f}m", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return np.hstack((frame, dashboard))

    def stop(self):
        cv2.destroyAllWindows()

def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
\"\"\"

with open(path, "w", encoding="utf-8") as f:
    f.write(node_code)

print("Clean permanent stop logic applied successfully!")
EOF