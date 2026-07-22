import fitz  # PyMuPDF

pdf_path = r"C:\Users\Manu\Desktop\Image to PDF 20260208 19.22.49.pdf"
output_path = r"C:\Users\Manu\Desktop\Face-Recognition-Attendance-main\face-recognition'\Face-Recognition-Attendance-Projects\Training_images\Manu M.jpg"

doc = fitz.open(pdf_path)
page = doc[0]

# Render page at high resolution
pix = page.get_pixmap(dpi=300)
pix.save(output_path)

doc.close()
print(f"Saved training image to: {output_path}")
