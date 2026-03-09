
import sys
import os
from unittest.mock import MagicMock, patch
import numpy as np

# Add the app directory to sys.path
sys.path.append('/home/kgirs-admin/kgirs/system')

from vehicle_detection import VehicleDetector

def test_filtering():
    # Mock YOLO model
    with patch('vehicle_detection.YOLO') as MockYOLO:
        mock_model = MagicMock()
        MockYOLO.return_value.to.return_value = mock_model
        
        # Initialize detector
        detector = VehicleDetector('mock_path.pt')
        
        # Mock results
        mock_box_truck = MagicMock()
        mock_box_truck.xyxy = [MagicMock(cpu=lambda: MagicMock(numpy=lambda: np.array([10, 10, 100, 100])))]
        mock_box_truck.conf = [0.9]
        mock_box_truck.cls = [3] # Truck
        
        mock_box_const = MagicMock()
        mock_box_const.xyxy = [MagicMock(cpu=lambda: MagicMock(numpy=lambda: np.array([20, 20, 200, 200])))]
        mock_box_const.conf = [0.8]
        mock_box_const.cls = [1] # Construction Equipment
        
        mock_result = MagicMock()
        mock_result.boxes = [mock_box_truck, mock_box_const]
        
        mock_model.return_value = [mock_result]
        
        # Run detection
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(dummy_frame)
        
        print(f"Detections: {detections}")
        
        # Verify
        classes = [d[2] for d in detections]
        assert 3 in classes, "Truck (class 3) should be detected"
        assert 1 not in classes, "Construction Equipment (class 1) should be filtered out"
        
        print("Verification SUCCESS: Construction Equipment filtered correctly.")

if __name__ == "__main__":
    try:
        test_filtering()
    except Exception as e:
        print(f"Verification FAILED: {e}")
        sys.exit(1)
