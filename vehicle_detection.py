from ultralytics import YOLO

class VehicleDetector:
    def __init__(self, model_path, confidence_threshold=0.7):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        print(f"Loading Vehicle Model from {model_path}...")
        try:
            self.model = YOLO(model_path).to('cuda')
        except Exception as e:
            print(f"Error loading vehicle model: {e}")
            raise e

    def track(self, frame):
        """
        Run YOLO tracking on the frame.
        Returns a list of tracked objects.
        """
        results = self.model.track(frame, persist=True, conf=self.confidence_threshold, verbose=False)
        tracked_objects = []
        
        for result in results:
            boxes = result.boxes
            if boxes.id is None:
                continue
            for box, track_id in zip(boxes, boxes.id):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                track_id = int(track_id)
                
                # Filter out 'Construction Equipment' (Class ID 1)
                if cls == 1:
                    continue
                    
                tracked_objects.append({
                    'bbox': [x1, y1, x2, y2],
                    'conf': conf,
                    'cls': cls,
                    'track_id': track_id
                })
        
        return tracked_objects
    
    @property
    def names(self):
        return self.model.names if hasattr(self.model, 'names') else {}
