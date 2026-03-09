import cv2
import os
from plate_identification import PlateIdentifier

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    plate_model_path = os.path.join(base_dir, "plate-best.pt")
    video_path = os.path.join(base_dir, "weight_brigde_test.mp4")

    # Initialize identifier
    identifier = PlateIdentifier(plate_model_path)

    # Open video and get a frame
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video: {video_path}")
        return

    # Read frames until we find a plate, or just check the first 100 frames
    print("Searching for a license plate in the video...")
    plate_found = False
    
    for _ in range(100):
        ret, frame = cap.read()
        if not ret:
            break
            
        crop, text = identifier.detect_plate(frame)
        
        if crop is not None and text:
            print(f"Success! Found plate text: {text}")
            
            output_path = os.path.join(base_dir, "test_plate_crop.jpg")
            cv2.imwrite(output_path, crop)
            print(f"Cropped plate saved to {output_path}")
            
            plate_found = True
            break
            
    if not plate_found:
        print("Could not find a clear plate in the first 100 frames.")

    cap.release()

if __name__ == "__main__":
    main()