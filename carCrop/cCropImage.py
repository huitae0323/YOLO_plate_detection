import torch
import torchvision.transforms.v2.functional as F
import glob
from torchvision.io import read_image
from torchvision.utils import save_image
import os
import numpy as np
from PIL import Image, ImageFile
from utils_ import resShape, loadPILtoTorch, quarterCrop

imgPath="/mnt/hdd_6tb_sdc/LHT/carImage/images/"+"**/*.png"
imgs=sorted(glob.glob(imgPath, recursive=True))
labelPath="/mnt/hdd_6tb_sdc/LHT/carImage/labels/"+"**/*.txt"
labels=sorted(glob.glob(labelPath, recursive=True))

print("=================정렬 끗============")

ImageFile.LOAD_TRUNCATED_IMAGES = True

margin=0.2

def cropResizeImage(imgs, labels, savePath):
    for i, (img, label) in enumerate(zip(imgs, labels)):
        try:
            image=read_image(img)
        except:
            image=loadPILtoTorch(img)
        with open(label, "r") as f:
            carBoxs=f.read().rstrip().split('\n')
        for _i, box in enumerate(carBoxs):
            imgName=f"crop{i+1}_{_i}.png"

            boxXYWH=box.split(' ')[1:]
            s=image.size()
            cropImage=F.crop(image,
                            top=int(float(boxXYWH[1])*s[1]),
                            left=int(float(boxXYWH[0])*s[2]),
                            height=int(float(boxXYWH[3])*s[1]),
                            width=int(float(boxXYWH[2])*s[2])
                            )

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

cropResizeImage(imgs[:1], labels[:1], "/home/lht/YOLO/test")
print("train 끝")
print("="*100)
# ResizeImage(imgValid, "/mnt/hdd_6tb_sdc/LHT/quarter/images/valid/", 0)
# print("valid 끝")
# print("="*100)
# from qpath import pathTestImage

# testImageRaw=glob.glob(pathTestImage+"**/*.jpg", recursive=True)
# testImageSavePath="/mnt/hdd_6tb/LHT/testImage/testImage/"

# ResizeImage(testImageRaw, testImageSavePath, 0)
# print("test 끝")