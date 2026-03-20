import os
import Basic.path as path

# wrongPath="/mnt/hdd_6tb/LHT/testImage/"

from pathlib import Path

def get_images_with_second_digit_one(directory_path):
    path_obj = Path(directory_path)
    valid_files = []
    train_files = []

    for file in path_obj.glob("images*.png"):
        filename = file.stem  # 확장자 제외 (예: 'images11')
        
        digit_part = filename.replace("images", "")
        if len(digit_part) >= 2 and digit_part[1] == '1':
            valid_files.append(file)
        else: train_files.append(file)
        

    return valid_files, train_files

# --- 사용 예시 ---


def fileMove(files, root):
    for f in files:
        destP=f.parent/root/f.name
        os.rename(f, destP)

# target_dir = "/mnt/hdd_6tb_sdc/LHT/carImage/labels/"
# vaild, train = get_images_with_second_digit_one(target_dir)

# fileMove(vaild, "valid")
# fileMove(train, "train")

target_dir = "/mnt/hdd_6tb_sdc/LHT/carImage/images/"
vaild, train = get_images_with_second_digit_one(target_dir)

fileMove(vaild, "valid")
fileMove(train, "train")