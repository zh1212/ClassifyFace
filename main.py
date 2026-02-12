# main.py
import os
from renamephotoes import rename_images_recursively
from faceanalysis import build_face_database
from classificationface import classify_faces
from classifyfromcamera import classify_from_camera  # 新增

# 配置输入输出路径
input_folder = r"\\192.168.121.170\脏脏包\镇江"
database_folder = r"C:\Users\z1305\Desktop\Work\MyCode\classifyFace\face"
output_folder = r"C:\Users\z1305\Desktop\Work\MyCode\classifyFace\output"
db_path = r"C:\Users\z1305\Desktop\Work\MyCode\classifyFace\face_db.pkl"

# ===============================
# 1️⃣ 如果数据库不存在，则重命名图片并生成数据库
# ===============================
if not os.path.exists(db_path):
    print(f"{db_path} 不存在，开始生成数据库...")
    rename_images_recursively(database_folder)
    build_face_database(database_folder, db_path=db_path)
else:
    print(f"{db_path} 已存在，跳过重命名和数据库生成步骤。")

# 3️⃣ 用户选择分类模式
mode = input("请选择分类模式 (1: 文件夹图片, 2: 摄像头实时): ").strip()

if mode == "1":
    # 分类文件夹中的图片
    classify_faces(input_folder, output_folder, db_path=db_path)
elif mode == "2":
    # 摄像头实时分类
    classify_from_camera(db_path=db_path)
else:
    print("无效选择，程序退出。")

print("全部流程执行完成！")
