import os
import cv2
import shutil
import pickle
import numpy as np
from insightface.app import FaceAnalysis

# ===============================
# 默认配置
# ===============================
DEFAULT_INPUT_ROOT = r"\\192.168.121.170\脏脏包\镇江"
DEFAULT_OUTPUT_ROOT = r"C:\Users\z1305\Desktop\Work\MyCode\classifyFace\output"
DB_PATH = "face_db.pkl"
SIMILARITY_THRESHOLD = 0.4
# ===============================

# 初始化模型（GPU）
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0)


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def classify_faces(input_source=None, output_root=None, db_path="face_db.pkl", return_result=False):
    """
    input_source: 可以是文件夹路径（str） 或 单张图片 ndarray
    output_root: 分类输出目录（仅文件夹模式有效）
    db_path: 人脸数据库路径
    return_result: True 时返回识别结果，而不保存图片（摄像头模式使用）
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"{db_path} 不存在，请先建立数据库！")
    with open(db_path, "rb") as f:
        database = pickle.load(f)

    # 文件夹模式
    if isinstance(input_source, str):
        input_root = input_source or DEFAULT_INPUT_ROOT
        output_root = output_root or DEFAULT_OUTPUT_ROOT
        os.makedirs(output_root, exist_ok=True)

        for root, dirs, files in os.walk(input_root):
            for file in files:
                if not file.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue

                img_path = os.path.join(root, file)
                img = cv2.imdecode(
                    np.fromfile(img_path, dtype=np.uint8),
                    cv2.IMREAD_COLOR
                )

                if img is None:
                    print(f"读取失败: {img_path}")
                    continue

                # 调用公共识别逻辑
                person_names = _recognize_faces(img, database)

                # 复制图片到对应目录
                for person_name in person_names:
                    person_dir = os.path.join(output_root, person_name)
                    os.makedirs(person_dir, exist_ok=True)

                    unique_name = file
                    save_path = os.path.join(person_dir, unique_name)
                    counter = 1
                    while os.path.exists(save_path):
                        name_only, ext = os.path.splitext(file)
                        unique_name = f"{name_only}_{counter}{ext}"
                        save_path = os.path.join(person_dir, unique_name)
                        counter += 1

                    shutil.copy(img_path, save_path)
                    print(f"{img_path}  →  {person_name}")

        print("\n全部递归分类完成！")

    # 单张图片模式（摄像头）
    elif isinstance(input_source, np.ndarray):
        img = input_source
        person_names = _recognize_faces(img, database)
        if return_result:
            return person_names  # 直接返回识别结果
        return

    else:
        raise ValueError("input_source 必须是文件夹路径或单张图片 ndarray")


def _recognize_faces(img, database):
    """
    核心识别逻辑，返回人脸名称列表
    """
    faces = app.get(img)
    if len(faces) == 0:
        return ["NoFace"]

    names = []
    for face in faces:
        embedding = face.embedding
        best_match = "Unknown"
        best_score = 0
        for name, db_emb in database.items():
            score = cosine_similarity(embedding, db_emb)
            if score > best_score:
                best_score = score
                best_match = name

        if best_score < SIMILARITY_THRESHOLD:
            names.append("Unknown")
        else:
            names.append(best_match)

    # 只保留已知人脸，Unknown 可选保留
    known_names = [n for n in names if n != "Unknown"]
    return list(set(known_names if known_names else ["Unknown"]))



if __name__ == "__main__":
    # 直接运行脚本时使用默认路径
    classify_faces()
