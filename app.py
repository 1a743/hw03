import streamlit as st
import cv2
import numpy as np
from PIL import Image

# 加载人脸检测模型（Haar 级联分类器）
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


def detect_faces(image):
    # 转换为 OpenCV 格式
    img = np.array(image.convert('RGB'))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # 检测人脸
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    # 绘制检测框
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
    return img, len(faces)


# Streamlit 界面
st.title("📸 Streamlit 人脸检测应用")
st.subheader("上传图片或选择示例图，查看人脸检测结果")

# 输入方式选择
option = st.radio("选择输入方式", ["上传图片", "选择示例图"])

if option == "上传图片":
    uploaded_file = st.file_uploader("选择一张图片", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
elif option == "选择示例图":
    # 示例图可以替换为内置资源
    sample_images = {
        "示例1": "sample1.jpg",
        "示例2": "sample2.jpg"
    }
    selected_sample = st.selectbox("选择示例图", list(sample_images.keys()))
    image = Image.open(sample_images[selected_sample])

# 执行检测并展示结果
if 'image' in locals():
    st.subheader("原始图片")
    st.image(image, use_column_width=True)

    if st.button("开始检测"):
        result_img, face_count = detect_faces(image)
        st.subheader(f"检测结果（共检测到 {face_count} 张人脸）")
        st.image(result_img, use_column_width=True)