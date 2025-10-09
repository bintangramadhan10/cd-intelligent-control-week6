import os
import cv2
from ultralytics import YOLO

# --- Load model YOLO ---
if os.path.exists("best.pt"):
    print("🔍 Pakai model custom: best.pt")
    model = YOLO("best.pt")
else:
    print("⚠️ best.pt tidak ditemukan, pakai default yolov8n-seg.pt")
    model = YOLO("yolov8n-seg.pt")

def combined_detection(image_path, save_path="combined_result.jpg"):
    """Gabungan Lane Detection (YOLO) + Canny Edge"""
    # --- Lane Detection ---
    results = model(image_path)
    lane_img = results[0].plot()  # hasil YOLO berupa numpy array (gambar)

    # --- Canny Edge ---
    gray = cv2.cvtColor(lane_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # --- Gabungkan hasil ---
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    combined = cv2.addWeighted(lane_img, 0.8, edges_colored, 0.5, 0)

    cv2.imshow("Combined Lane + Canny", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    cv2.imwrite(save_path, combined)
    print(f"Hasil gabungan disimpan ke {save_path}")

# Contoh penggunaan
if __name__ == "__main__":
    combined_detection("rail_segmentation/test/images/1000195092_0011-0_jpeg.rf.1eae7f637435330f6d28c42aa8052bbf.jpg")
