from PIL import Image
import torch
import torchvision.transforms.v2.functional as F
import glob
from torchvision.io import read_image
from torchvision.utils import save_image
import os
import numpy as np


def resShape(longest, shape):
    ratio = 640 / longest
    return tuple(min(640, round(x * ratio)) for x in shape)

def loadPILtoTorch(path):
    with Image.open(path) as img:
        img = img.convert("RGB")
        return F.to_image(img)
    
def bboxProc(bboxRaw, shape):
    center_x = bboxRaw[0] + (bboxRaw[2] / 2)
    center_y = bboxRaw[1] + (bboxRaw[3] / 2)
    
    return [
        center_x / shape[0], 
        center_y / shape[1], 
        bboxRaw[2] / shape[0], 
        bboxRaw[3] / shape[1]
    ]

def pathMatching(goalPath, paths):
    gp=goalPath.split("/")[-2:]
    gp0=gp[0].split("_", 1)[1]
    gp1=gp[1].split(".")[0]
    for p in paths:
        sliceP=p.split("/")[-2:]
        sliceP0=gp[0].split("_", 1)[1]
        if gp0==sliceP0 and gp1==sliceP[1].split(".")[0]:
            return p