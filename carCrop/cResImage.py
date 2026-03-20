from cpath import pathProcImage
import torch
import torchvision.transforms.v2.functional as F
import glob
from torchvision.io import read_image
from torchvision.utils import save_image
import os
import numpy as np
from PIL import Image, ImageFile
from utils_ import resShape, loadPILtoTorch, quarterCrop

imgPath="/mnt/hdd_6tb_sdc/LHT/carImage/Training/01.원천데이터/"+"**/*.jpg"
imgs=sorted(glob.glob(imgPath, recursive=True))

print("=================정렬 끗============")

ImageFile.LOAD_TRUNCATED_IMAGES = True


def ResizeImage(imgs,  savePath, cnt):
    for i, img in enumerate(imgs):
        try:
            image=read_image(img)
        except:
            image=loadPILtoTorch(img)
       
        imgName=f"images{i+1+cnt}.png"

        longestLine=max(image.shape)
        try:
            resizeShape=resShape(longestLine, image.shape[1:])
        except:
            breakpoint()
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
        if i%1000==0: print(f"{len(imgs)} 장 중 {i+1} 장 완료")


# ResizeImage(imgTrain, pathProcImage+"train/", 0)
# print("train 끝")
# print("="*100)

ResizeImage(imgs, "/mnt/hdd_6tb_sdc/LHT/carImage/images/", 0)
print("train 끝")
print("="*100)
# from qpath import pathTestImage

# testImageRaw=glob.glob(pathTestImage+"**/*.jpg", recursive=True)
# testImageSavePath="/mnt/hdd_6tb/LHT/testImage/testImage/"

# ResizeImage(testImageRaw, testImageSavePath, 0)
# print("test 끝")