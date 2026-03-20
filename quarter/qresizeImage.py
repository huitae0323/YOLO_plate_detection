from qpath import pathTrain, pathValid, pathProcImage
import torch
import torchvision.transforms.v2.functional as F
import glob
from torchvision.io import read_image
from torchvision.utils import save_image
import os
import numpy as np
from PIL import Image, ImageFile
from utils_ import resShape, loadPILtoTorch, quarterCrop

imgTrainPath="/mnt/hdd_6tb_sdc/LHT/processed_original/images/train/"+"**/*.png"
imgTrain=sorted(glob.glob(imgTrainPath, recursive=True))
imgValidPath="/mnt/hdd_6tb_sdc/LHT/processed_original/images/valid/"+"**/*.png"
imgValid=sorted(glob.glob(imgValidPath, recursive=True))

print("=================정렬 끗============")

ImageFile.LOAD_TRUNCATED_IMAGES = True

margin=0.2

def ResizeImage(imgs, savePath, cnt):
    for i, img in enumerate(imgs):
        try:
            image=read_image(img)
        except:
            image=loadPILtoTorch(img)
        for n in range(4):
            imgName=f"image_{i+1+cnt}_{n}.png"
            topLeft=[(0, 0), (0.5-margin, 0), (0, 0.5-margin), (0.5-margin, 0.5-margin)]
            cropImage=quarterCrop(image, topLeft[n], margin)

            longestLine=max(cropImage.shape)
            resizeShape=resShape(longestLine, cropImage.shape[1:])

            resizeImg=F.resize(
                inpt=cropImage,
                size=resizeShape
            )
            resizeImg=resizeImg.to(torch.float32)

            save_image(
                tensor=resizeImg,
                fp=savePath+imgName,
                normalize=True,
                value_range=(0,255)
            )
        if i%1000==0: print(f"{len(imgs)} 장 중 {i+1} 장 완료")


# ResizeImage(imgTrain, pathProcImage+"train/", 0)
# print("train 끝")
# print("="*100)

ResizeImage(imgTrain[182953:], "/mnt/hdd_6tb_sdc/LHT/quarter/images/train/", 182953)
print("train 끝")
print("="*100)
ResizeImage(imgValid, "/mnt/hdd_6tb_sdc/LHT/quarter/images/valid/", 0)
print("valid 끝")
print("="*100)
# from qpath import pathTestImage

# testImageRaw=glob.glob(pathTestImage+"**/*.jpg", recursive=True)
# testImageSavePath="/mnt/hdd_6tb/LHT/testImage/testImage/"

# ResizeImage(testImageRaw, testImageSavePath, 0)
# print("test 끝")