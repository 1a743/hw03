import face_recognition

# 加载示例图像
image = face_recognition.load_image_file("test_image.jpg")

# 查找图像中的所有人脸位置
face_locations = face_recognition.face_locations(image)

print(f"在图像中找到 {len(face_locations)} 张人脸。")