import os
import re
import shutil
import hashlib
import urllib.parse
from pathlib import Path

from kaistudy.config import load_settings

def get_unique_filename(file_path: Path) -> str:
    """生成带有路径哈希前缀的唯一文件名，防止不同文件夹下的同名图片覆盖"""
    # 获取文件的绝对路径字符串，并计算短哈希
    path_hash = hashlib.md5(str(file_path.resolve()).encode('utf-8')).hexdigest()[:8]
    return f"{path_hash}_{file_path.name}"

def centralize_images_and_update_md(source_dir: str, target_img_dir: str):
    source_path = Path(source_dir).resolve()
    target_path = Path(target_img_dir).resolve()
    # 如果目标图片库文件夹不存在，则创建
    if not target_path.exists():
        target_path.mkdir(parents=True)
        print(f"创建了集中图库目录: {target_path}")

    image_exts = {'.png', '.jpg', '.jpeg', '.gif', '.svg'}
    # 记录：{ 原始绝对路径 : 移动后的新绝对路径 }
    image_registry = {}
    print("\n--- [Phase 1] 开始扫描并移动图片 ---")
    all_files = list(source_path.rglob('*'))
    moved_count = 0
    for file in all_files:
        if file.is_file() and file.suffix.lower() in image_exts:
            # 跳过已经在目标文件夹里的图片
            if target_path in file.parents:
                continue
            # 生成唯一文件名并构建新路径
            new_name = get_unique_filename(file)
            new_file_path = target_path / new_name
            # 剪切(移动)文件
            try:
                shutil.move(str(file), str(new_file_path))
                image_registry[file.resolve()] = new_file_path
                moved_count += 1
            except Exception as e:
                print(f"移动文件 {file.name} 时出错: {e}")
    print(f"成功将 {moved_count} 张图片集中移动到了图库中。")
    print("\n--- [Phase 2] 开始更新 Markdown 文件中的图片引用 ---")
    md_files = list(source_path.rglob('*.md')) + list(source_path.rglob('*.mdx'))
    updated_md_count = 0
    # 正则表达式匹配 Markdown 图片语法: ![alt](path)
    md_img_pattern = re.compile(r'!\[(.*?)\]\((.*?)\)')
    for md_file in md_files:
        try:
            content = md_file.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            # 极少数文件可能不是 utf-8 编码，尝试带 errors='replace' 读取
            content = md_file.read_text(encoding='utf-8', errors='replace')
        original_content = content
        # 内部替换函数
        def replace_img_link(match):
            alt_text = match.group(1)
            old_img_rel_path = match.group(2)
            # 忽略网络图片和 Base64 图片
            if old_img_rel_path.startswith(('http://', 'https://', 'data:')):
                return match.group(0)
            # 清理路径 (去掉 url 编码和末尾的参数，如 ?raw=true)
            clean_path = urllib.parse.unquote(old_img_rel_path.split('?')[0].split('#')[0])
            try:
                # 计算这个引用指向的原始绝对路径
                original_img_abs_path = (md_file.parent / clean_path).resolve()
            except Exception:
                return match.group(0)  # 路径解析错误，保持原样
            # 如果这个图片在我们的移动记录里
            if original_img_abs_path in image_registry:
                new_img_abs_path = image_registry[original_img_abs_path]
                # 计算从当前 md 文件到新图片位置的相对路径
                new_rel_path = os.path.relpath(new_img_abs_path, md_file.parent)
                new_rel_path = new_rel_path.replace('\\', '/')
                return f"![{alt_text}]({new_rel_path})"
            else:
                # 图片没找到，保持原样
                return match.group(0)
        # 执行正则替换
        new_content = md_img_pattern.sub(replace_img_link, content)
        # 如果内容有改变，则写回文件
        if new_content != original_content:
            md_file.write_text(new_content, encoding='utf-8')
            updated_md_count += 1
    print(f"成功更新了 {updated_md_count} 个 Markdown 文件的图片引用。")

if __name__ == "__main__":
    # 数据总目录
    SOURCE_DIRECTORY = os.getenv("PROCESSED_DIR", str(load_settings().data_dir / "processed"))
    # 存放图片目录
    TARGET_IMAGE_DIRECTORY = os.getenv("IMAGE_ASSET_DIR", str(load_settings().data_dir / "processed" / "images"))
    centralize_images_and_update_md(SOURCE_DIRECTORY, TARGET_IMAGE_DIRECTORY)