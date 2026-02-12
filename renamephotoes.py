from pathlib import Path


def rename_images_recursively(root_folder):
    """
    遍历 root_folder 下的所有子文件夹，
    在每个子文件夹内将图片重命名为 1.jpg 2.jpg ...
    并强制统一为 .jpg 扩展名
    """

    root = Path(root_folder)

    if not root.exists():
        print(f"❌ 文件夹不存在: {root_folder}")
        return

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}

    # 遍历所有子文件夹
    for subfolder in root.iterdir():
        if not subfolder.is_dir():
            continue

        print(f"\n📂 正在处理文件夹: {subfolder.name}")

        image_files = [
            f for f in subfolder.iterdir()
            if f.suffix.lower() in image_extensions and f.is_file()
        ]

        image_files.sort()

        if not image_files:
            print("⚠ 没有图片，跳过")
            continue

        # 第一步：临时改名，防止冲突
        temp_files = []
        for i, file in enumerate(image_files):
            temp_name = subfolder / f"__temp_{i}.tmp"
            file.rename(temp_name)
            temp_files.append(temp_name)

        # 第二步：正式改名为 1.jpg 2.jpg ...
        for idx, temp_file in enumerate(temp_files, start=1):
            new_name = subfolder / f"{idx}.jpg"
            temp_file.rename(new_name)

        print(f"✅ 完成 {len(temp_files)} 张图片重命名")


if __name__ == "__main__":
    # 🔥 修改为你的总文件夹路径
    root_path = r"face/"

    rename_images_recursively(root_path)
