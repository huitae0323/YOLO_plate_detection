import Basic.path as path
import glob
import torch
import os

# imgTrainPath=path.pathTrain+"**/*.jpg"
# imgValidPath=path.pathValid+"**/*.jpg"

# imgTrain=glob.glob(imgTrainPath, recursive=True)
# imgValid=glob.glob(imgValidPath, recursive=True)

# labelTrainPath=path.pathTrain+"**/*.json"
# labelValidPath=path.pathValid+"**/*.json"

# path1=glob.glob(path.pathProcLabel+"train/"+"**/*.txt", recursive=True)
# path2=glob.glob(path.pathProcLabel+"valid/"+"**/*.txt", recursive=True)

# labelPath="/mnt/hdd_6tb_sdc/LHT/carImage/labels/**/*.txt"
# label=sorted(glob.glob(labelPath, recursive=True))
# paths=sorted(glob.glob("/mnt/hdd_6tb_sdc/LHT/processed_original/images/**/*.png", recursive=True))
# for p in paths:
#     os.remove(p)



# simg=sorted(os.listdir("/mnt/hdd_6tb_sdc/LHT/carImage/Training/01.원천데이터/"))
# slbl=sorted(os.listdir("/mnt/hdd_6tb_sdc/LHT/carImage/Training/02.라벨링데이터/"))
# img=[i.split("_", maxsplit=1)[-1].rsplit('.')[0] for i in simg]
# lbl=[i.split("_", maxsplit=1)[-1].rsplit('.')[0] for i in slbl]
# with open("/mnt/hdd_6tb_sdc/LHT/testImage/labels/image15.txt", "r") as f:
#     carBoxs=f.read().rstrip().split('\n')

print("끝")