import os
import cv2
import numpy as np
import pickle
from insightface.app import FaceAnalysis

# ===============================
# 默认配置
# ===============================
DEFAULT_FACES_PATH = "face"
DEFAULT_DB_PATH = "face_db.pkl"
USE_GPU = 0  # 没有GPU改成 -1
# ===============================

# 初始化模型
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=USE_GPU)


def build_face_database(faces_path=None, db_path=None):
    """
    构建人脸数据库，将每个人的多张图片 embedding 平均后保存为 pickle 文件

    :param faces_path: 存放人脸子文件夹的根目录，默认使用 DEFAULT_FACES_PATH
    :param db_path: 保存数据库的文件路径，默认使用 DEFAULT_DB_PATH
    """
    faces_path = faces_path or DEFAULT_FACES_PATH
    db_path = db_path or DEFAULT_DB_PATH

    database = {}

    for person_name in os.listdir(faces_path):

        person_dir = os.path.join(faces_path, person_name)
        if not os.path.isdir(person_dir):
            continue

        embeddings = []

        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path)

            # 🔥 检查图片是否读取成功
            if img is None:
                print(f"图片读取失败: {img_path}")
                continue

            faces = app.get(img)

            if len(faces) > 0:
                embeddings.append(faces[0].embedding)
            else:
                print(f"未检测到人脸: {img_path}")

        if len(embeddings) > 0:
            mean_embedding = np.mean(embeddings, axis=0)
            database[person_name] = mean_embedding
            print(f"已录入 {person_name}，使用 {len(embeddings)} 张图片")
        else:
            print(f"{person_name} 未检测到有效人脸")

    # 保存数据库
    with open(db_path, "wb") as f:
        pickle.dump(database, f)

    print(f"数据库建立完成，已保存到 {db_path}")
    return database


if __name__ == "__main__":
    # 直接运行脚本时使用默认路径
    build_face_database()
