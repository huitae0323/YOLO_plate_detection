from path import pathValid, pathProcImage
import torch
import torchvision.transforms.v2.functional as F
import glob
from torchvision.io import read_image
from torchvision.utils import save_image
import os
import numpy as np
from PIL import Image, ImageFile
from utils_ import resShape, loadPILtoTorch

imgTrainPath="/mnt/hdd_6tb_sdc/YOLO_Object_Detection_Dataset/data/Train/**/*.jpg"
imgTrain=sorted(glob.glob(imgTrainPath, recursive=True))

imgValidPath="/mnt/hdd_6tb_sdc/YOLO_Object_Detection_Dataset/data/Validation/**/*.jpg"
imgValid=sorted(glob.glob(imgValidPath, recursive=True))


ImageFile.LOAD_TRUNCATED_IMAGES = True

def ResizeImage(imgs, savePath, cnt):
    for i, img in enumerate(imgs):
        imgName=f"image{i+1+cnt}.png"
        try:
            image=read_image(img)
        except:
            image=loadPILtoTorch(img)
        longestLine=max(image.shape)
        resizeShape=resShape(longestLine, image.shape[1:])
        resizeImg=F.resize(
            inpt=image,
            size=resizeShape
        )
        resizeImg=resizeImg.to(torch.float32)
        save_image(
            tensor=resizeImg,
            fp=savePath+imgName,
            normalize=True,
            value_range=(0,255)
        )
        if i%1000==0: print(f"{len(imgs)} 개 중 {i+1} 장 완료")

print("="*100)
ResizeImage(imgTrain[:13300], "/mnt/hdd_6tb_sdc/LHT/processed_original/images/train/", 0)
print("Test 끝")
print("="*100)
ResizeImage(imgValid, "/mnt/hdd_6tb_sdc/LHT/processed_original/images/valid/", 0)
print("valid 끝")
# ResizeImage(imgTest, "/mnt/hdd_6tb_sdc/LHT/testImage/images/", 0)
# print("test 끝")