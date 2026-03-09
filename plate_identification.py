import cv2
import easyocr
from ultralytics import YOLO
import numpy as np

class PlateIdentifier:
    def __init__(self, plate_model_path):
        self.plate_model_path = plate_model_path
        print(f"Loading Plate Model from {plate_model_path}...")
        try:
            # Load plate detection model
            self.model = YOLO(plate_model_path).to('cuda')
        except Exception as e:
            print(f"Error loading plate model: {e}")
            self.model = None

        # Initialize EasyOCR
        print("Initializing EasyOCR...")
        self.reader = easyocr.Reader(['en'], gpu=True)

    def detect_plate(self, frame, bbox=None):
        """
        detect_plate extracts the ROI from the frame based on the bbox,
        runs YOLO to find the plate, and runs EasyOCR on the plate crop.
        If bbox is None, it runs on the entire frame.
        """
        if self.model is None:
            return None, None

        if bbox is not None:
            x1, y1, w, h = map(int, bbox)
            x2, y2 = x1 + w, y1 + h
            height, width = frame.shape[:2]
            
            # Padding for truck crop
            pad = 5
            crop_y1 = max(0, y1 - pad)
            crop_y2 = min(height, y2 + pad)
            crop_x1 = max(0, x1 - pad)
            crop_x2 = min(width, x2 + pad)

            truck_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        else:
            truck_crop = frame
        
        if truck_crop.size == 0:
            return None, None

        # 1. Run YOLO on the Truck Crop to find the plate
        results = self.model(truck_crop, conf=0.3, verbose=False)
        
        plate_crop = None
        
        for result in results:
            for box in result.boxes:
                 px1, py1, px2, py2 = map(int, box.xyxy[0].cpu().numpy())
                 
                 # Coordinates are relative to truck_crop
                 plate_crop = truck_crop[py1:py2, px1:px2]
                 break # Take first confident plate
        
        if plate_crop is None or plate_crop.size == 0:
            return None, None

        # 2. Grayscale
        gray_plate = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        
        # 3. OCR
        ocr_results = self.reader.readtext(gray_plate)
        
        text = None
        if ocr_results:
            # Return best match or joined text
            text = " ".join([res[1] for res in ocr_results])
            
        return plate_crop, text
