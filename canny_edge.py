import cv2

def canny_edge_detection(image_path, save_path="canny_result.jpg"):
    """Deteksi tepi dengan Canny Edge"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

    img_blur = cv2.GaussianBlur(img, (5, 5), 0)
    edges = cv2.Canny(img_blur, 50, 150)

    cv2.imshow("Canny Edge Detection", edges)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    cv2.imwrite(save_path, edges)
    print(f"Hasil Canny Edge disimpan ke {save_path}")

# Contoh penggunaan
if __name__ == "__main__":
    canny_edge_detection("rail_segmentation/test/images/1000195092_0011-0_jpeg.rf.1eae7f637435330f6d28c42aa8052bbf.jpg")
