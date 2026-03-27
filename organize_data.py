import os
import shutil
import glob

# ==================== 配置区域 ====================
SOURCE_ROOT = r"D:\SleepProject\archive\ISURC_3"  

# 2. 目标文件夹 
TARGET_DIR = r"D:\SleepProject\data_raw"
# =================================================

def main():
    if not os.path.exists(SOURCE_ROOT):
        print(f"❌ 错误：找不到源文件夹: {SOURCE_ROOT}")
        print("请修改代码中的 SOURCE_ROOT 变量为你下载数据的实际路径。")
        return

    if not os.path.exists(TARGET_DIR):
        os.makedirs(TARGET_DIR)
        print(f"创建目标文件夹: {TARGET_DIR}")

    print(f"正在扫描: {SOURCE_ROOT} ...")
    
    count = 0
    # 遍历 1 到 10 号病人
    for i in range(1, 11):
        found_rec = False
        found_txt = False
        
        # 1. 寻找 .rec 文件 (信号文件)
        # 我们使用递归搜索，因为文件夹结构可能是 ISURC_3/1/1.rec 或 ISURC_3/1/1/1.rec
        search_pattern_rec = os.path.join(SOURCE_ROOT, "**", f"{i}.rec")
        rec_files = glob.glob(search_pattern_rec, recursive=True)
        
        # 2. 寻找 .txt 文件 (标签文件，我们只用专家1的评分，通常是 i_1.txt)
        search_pattern_txt = os.path.join(SOURCE_ROOT, "**", f"{i}_1.txt")
        txt_files = glob.glob(search_pattern_txt, recursive=True)

        # 处理 rec 文件
        if rec_files:
            src = rec_files[0] # 取第一个找到的
            dst = os.path.join(TARGET_DIR, f"subject{i}.rec")
            shutil.copy2(src, dst)
            print(f"[Subject {i}] 信号文件: ✅ 成功 (重命名为 subject{i}.rec)")
            found_rec = True
        else:
            print(f"[Subject {i}] 信号文件: ❌ 未找到 {i}.rec")

        # 处理 txt 文件
        if txt_files:
            src = txt_files[0]
            dst = os.path.join(TARGET_DIR, f"subject{i}.txt")
            shutil.copy2(src, dst)
            print(f"[Subject {i}] 标签文件: ✅ 成功 (重命名为 subject{i}.txt)")
            found_txt = True
        else:
            print(f"[Subject {i}] 标签文件: ❌ 未找到 {i}_1.txt")

        if found_rec and found_txt:
            count += 1

    print("-" * 30)
    print(f"处理完成！成功提取了 {count}/10 个完整受试者数据。")
    print(f"文件位置: {TARGET_DIR}")
    
    if count == 10:
        print("\n✅ 数据准备就绪！")
        print("下一步请运行: python preprocess.py")
    else:
        print("\n⚠️ 似乎有文件缺失，请检查路径是否正确。")

if __name__ == "__main__":
    main()
