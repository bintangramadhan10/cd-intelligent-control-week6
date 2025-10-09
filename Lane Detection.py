import os
from ultralytics import YOLO

# --- Cek model ---
if os.path.exists("best.pt"):
    print("🔍 Pakai model custom: best.pt")
    model = YOLO("best.pt")
else:
    print("⚠️ best.pt tidak ditemukan, pakai default yolov8n-seg.pt")
    model = YOLO("yolov8n-seg.pt")

def detect_rail_lane(image_path, save_path="lane_detection_result.jpg"):
    """Deteksi jalur rel dengan YOLOv8 Instance Segmentation"""
    results = model(image_path, show=True)
    results[0].save(filename=save_path)
    print(f"Hasil Lane Detection disimpan ke {save_path}")

# Contoh penggunaan
if __name__ == "__main__":
    detect_rail_lane("rail_segmentation/test/images/1000195092_0011-0_jpeg.rf.1eae7f637435330f6d28c42aa8052bbf.jpg")
