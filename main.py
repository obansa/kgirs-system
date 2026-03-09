import cv2
import numpy as np
from db import SessionLocal
from models import TruckRecord
from datetime import datetime
import os
from dotenv import load_dotenv
import subprocess
import signal
import time
import threading

# Import new components
from vehicle_detection import VehicleDetector
from plate_identification import PlateIdentifier

load_dotenv()

# ==============================================================================
# CONFIGURATION
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Path to save images for the dashboard
UPLOADS_DIR = os.environ.get("UPLOADS_DIR", "./data/images")
os.makedirs(UPLOADS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(BASE_DIR, "last.pt")
PLATE_MODEL_PATH = os.path.join(BASE_DIR, "plate-best.pt")
VIDEO_PATH = os.path.join(BASE_DIR, "weight_brigde_test.mp4")
IP_CAMERA_URL = os.environ.get("IP_CAMERA_URL")
RTSP_STREAM_URL = os.environ.get("RTSP_STREAM_URL")

# Counting Line Configuration
LINE_POSITION_RATIO = 0.5  
LINE_ANGLE = 30 

# Filters
MIN_AREA = 50000
CONFIDENCE_THRESHOLD = 0.7

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def intersect(p1, p2, p3, p4):
    """
    Check if line segment p1-p2 intersects with line segment p3-p4.
    """
    def ccw(A, B, C):
        return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

    return ccw(p1, p3, p4) != ccw(p2, p3, p4) and ccw(p1, p2, p3) != ccw(p1, p2, p4)

def calculate_line_endpoints(width, height, ratio, angle_deg):
    """
    Calculate start and end points of a line centered at (width/2, height*ratio)
    and rotated by angle_deg.
    """
    cx = width // 2
    cy = int(height * ratio)
    
    line_length = width * 0.9
    
    angle_rad = np.radians(angle_deg)
    dx = (line_length / 2) * np.cos(angle_rad)
    dy = (line_length / 2) * np.sin(angle_rad)
    
    p1 = (int(cx - dx), int(cy - dy))
    p2 = (int(cx + dx), int(cy + dy))
    
    return p1, p2


# ==============================================================================
# MULTI-CAMERA UTILS
# ==============================================================================

class FrameReader:
    """
    Reads frames from a video source in a separate thread to ensure 
    we always have the latest frame available without blocking.
    """
    def __init__(self, source):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()
        
    def start(self):
        t = threading.Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self
        
    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                # If EOF or disconnect, try to reconnect or loop if file
                if isinstance(self.source, str) and not self.source.startswith("rtsp") and not self.source.startswith("http"):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    time.sleep(1)
                    self.cap = cv2.VideoCapture(self.source)
                    continue
            
            with self.lock:
                self.frame = frame
        
        if self.cap:
            self.cap.release()
                
    def get_frame(self):
        with self.lock:
            return self.frame if self.frame is not None else None

    def stop(self):
        self.stopped = True


# ==============================================================================
# SIGNAL HANDLING
# ==============================================================================

running = True

def shutdown(signum, frame):
    global running
    running = False

signal.signal(signal.SIGTERM, shutdown)
signal.signal(signal.SIGINT, shutdown)


# ==============================================================================
# MAIN PROCESSING LOOP
# ==============================================================================

def main():
    if not RTSP_STREAM_URL:
        print("Warning: RTSP_STREAM_URL not set in .env. Streaming will be disabled or fail.")
    
    # 1. Initialize Components
    try:
        vehicle_detector = VehicleDetector(MODEL_PATH, CONFIDENCE_THRESHOLD)
        plate_identifier = PlateIdentifier(PLATE_MODEL_PATH)
    except Exception as e:
        print(f"Error initializing models: {e}")
        return

    # 3. Open Video
    source = VIDEO_PATH
    using_ip_camera = False
    
    if IP_CAMERA_URL:
        print(f"Attempting to connect to IP Camera: {IP_CAMERA_URL}")
        cap = cv2.VideoCapture(IP_CAMERA_URL)
        if cap.isOpened():
            source = IP_CAMERA_URL
            using_ip_camera = True
            print("Connected to IP Camera.")
        else:
             print(f"Failed to connect to IP Camera at {IP_CAMERA_URL}. Fallback to {VIDEO_PATH}")
    
    if not using_ip_camera:
        if not os.path.exists(VIDEO_PATH):
            print(f"Video file {VIDEO_PATH} not found and no IP found.")
            return

        print(f"Opening video source {source}...")
        cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source {source}.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps: # Check for NaN
        fps = 25
    
    line_start, line_end = calculate_line_endpoints(width, height, LINE_POSITION_RATIO, LINE_ANGLE)

    counted_ids = set()
    previous_centers = {} 
    truck_count = 0

    # 4. Initialize RTSP Streamer (FFmpeg)
    ffmpeg_process = None
    if RTSP_STREAM_URL:
        command = [
            "ffmpeg",
            "-loglevel", "error",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-an",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-tune", "zerolatency",
            "-rtsp_transport", "tcp",
            "-f", "rtsp",
            RTSP_STREAM_URL
        ]

        try:
            print(f"Starting RTSP stream to {RTSP_STREAM_URL}...")
            ffmpeg_process = subprocess.Popen(command, stdin=subprocess.PIPE)
        except Exception as e:
            print(f"Failed to start FFmpeg: {e}")
            ffmpeg_process = None

    print("Starting processing loop...")
    try:
        while running:
            ret, frame = cap.read()
            if not ret:
                if not using_ip_camera:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    print("IP Camera stream lost. Attempting reconnect...")
                    cap.release()
                    time.sleep(1) 
                    cap = cv2.VideoCapture(IP_CAMERA_URL)
                    if not cap.isOpened():
                        print("Could not reconnect. Retrying...")
                        time.sleep(2)
                        continue
                    continue

            # Capture clean frame for saving (before annotations)
            clean_frame = frame.copy()

            # --- Detection and Tracking ---
            tracks = vehicle_detector.track(frame)

            # --- Line Crossing & Vis ---
            cv2.line(frame, line_start, line_end, (0, 0, 255), 2)

            for track in tracks:
                track_id = track['track_id']
                x1, y1, x2, y2 = track['bbox']
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                current_center = (cx, cy)

                if track_id in previous_centers:
                    prev_center = previous_centers[track_id]
                    
                    if intersect(prev_center, current_center, line_start, line_end):
                            counted_ids.add(track_id)
                            truck_count += 1
                            cv2.line(frame, line_start, line_end, (0, 255, 255), 4)

                            conf = track['conf']
                            print(f"Truck {track_id} with confidence {conf:.2f} Crossed!")
                            
                            # crop vehicle with 20px padding
                            pad = 20
                            h, w = clean_frame.shape[:2]
                            crop_y1 = max(0, y1 - pad)
                            crop_y2 = min(h, y2 + pad)
                            crop_x1 = max(0, x1 - pad)
                            crop_x2 = min(w, x2 + pad)
                            
                            vehicle_crop = clean_frame[crop_y1:crop_y2, crop_x1:crop_x2]
                            
                            plate_text_val = ""
                            final_img = vehicle_crop.copy() if vehicle_crop.size > 0 else clean_frame.copy()
                            
                            if vehicle_crop.size > 0:
                                plate_crop, p_text = plate_identifier.detect_plate(vehicle_crop)
                                if p_text:
                                    plate_text_val = p_text

                                # embed plate image by top edge and text underneath
                                if plate_crop is not None and plate_crop.size > 0:
                                    ph, pw = plate_crop.shape[:2]
                                    margin = 5
                                    # check bounds
                                    if margin + ph < final_img.shape[0] and margin + pw < final_img.shape[1]:
                                        final_img[margin:margin+ph, margin:margin+pw] = plate_crop
                                        if plate_text_val:
                                            # Put text underneath plate
                                            cv2.putText(final_img, plate_text_val, (margin, margin + ph + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                            
                            # Save clean image
                            now = datetime.now()
                            img_filename = f"truck_{track_id}_{now.strftime('%Y%m%d_%H%M%S')}.jpg"
                            img_path = os.path.join(UPLOADS_DIR, img_filename)
                            cv2.imwrite(img_path, final_img)
                            
                            image_url = f"/uploads/{img_filename}"
                            
                            try:
                                db = SessionLocal()
                                record = TruckRecord(
                                    license_plate=plate_text_val,
                                    time=now.strftime("%H:%M"),
                                    date=now.strftime("%Y-%m-%d"),
                                    image_url=image_url,
                                    status="pending"
                                )
                                db.add(record)
                                db.commit()
                                db.close()
                                print(f"Recorded truck {track_id} in database.")
                            except Exception as e:
                                print(f"DB Error: {e}")

                previous_centers[track_id] = current_center

                color = (0, 255, 0)
                if track_id in counted_ids:
                    color = (0, 255, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, current_center, 4, color, -1)
                
                class_id = track['cls']
                val = ""
                if class_id is not None and class_id in vehicle_detector.names:
                     val = vehicle_detector.names[class_id]
                
                label = f"ID: {track_id} {val}"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # --- UI Overlay ---
            cv2.putText(frame, f"Truck Count: {truck_count}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            # --- Stream to RTSP ---
            if ffmpeg_process:
                if ffmpeg_process.poll() is not None:
                    print("FFmpeg died. Restarting...")
                    ffmpeg_process = subprocess.Popen(command, stdin=subprocess.PIPE)
                else:
                    try:
                        ffmpeg_process.stdin.write(frame.tobytes())
                    except BrokenPipeError:
                        print("Broken pipe. Restarting FFmpeg...")
                        ffmpeg_process = subprocess.Popen(command, stdin=subprocess.PIPE)


    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        cap.release()
        if ffmpeg_process:
            ffmpeg_process.stdin.close()
            ffmpeg_process.wait()

if __name__ == "__main__":
    main()
