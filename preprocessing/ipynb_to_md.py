import os
import subprocess
from pathlib import Path

def convert_and_cleanup_notebooks(directory_path):
    target_dir = Path(directory_path)
    # 检查目录是否存在
    if not target_dir.exists() or not target_dir.is_dir():
        print(f"目录 '{directory_path}' 不存在")
        return
    # 递归查找当前目录及所有子目录下的文件
    notebooks = list(target_dir.rglob('*.ipynb'))
    total_files = len(notebooks)
    if total_files == 0:
        print("未找到 .ipynb 文件。")
        return
    print(f"共找到 {total_files} 个 Jupyter Notebook 文件。")
    print("开始转换并清理\n")
    success_count = 0
    error_count = 0
    for index, nb_path in enumerate(notebooks, 1):
        print(f"[{index}/{total_files}] 正在处理: {nb_path.name}")
        # 组装转换命令
        cmd = ['jupyter', 'nbconvert', '--to', 'markdown', str(nb_path)]
        try:
            # 执行命令，capture_output=True 用于捕获错误信息以便排查
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', check=False)
            # 第一重校验：检查终端命令是否成功执行 (returncode 为 0)
            if result.returncode == 0:
                # 预期生成的 md 文件路径 (即后缀换成 .md)
                expected_md_path = nb_path.with_suffix('.md')
                # 第二重校验：检查物理硬盘上是否真的出现了生成的 .md 文件
                if expected_md_path.exists():
                    try:
                        nb_path.unlink()
                        print(f"转换成功，已安全删除原文件。")
                        success_count += 1
                    except Exception as e:
                        print(f"转换已成功，但删除原文件时被系统拒绝: {e}")
                        error_count += 1
                else:
                    print(f" 异常：命令执行成功，但找不到生成的 Markdown 文件，取消删除。")
                    error_count += 1
            else:
                print(f"转换失败，原文件已保留。错误信息片段:")
                # 打印错误信息
                print(f"{result.stderr.strip().splitlines()[-1] if result.stderr else '未知错误'}")
                error_count += 1
        except FileNotFoundError:
            print("\n严重错误：找不到 'jupyter' 命令。")
            print("请确保你已经在当前环境中运行了: pip install jupyter")
            return
        except Exception as e:
            print(f"发生未知程序错误: {e}")
            error_count += 1

    print(f"总文件数: {total_files} | 成功转换并清理: {success_count} | 失败/跳过: {error_count}")

if __name__ == "__main__":
    TARGET_DIRECTORY = os.getenv("PROCESSED_DIR", "./data/processed")
    convert_and_cleanup_notebooks(TARGET_DIRECTORY)