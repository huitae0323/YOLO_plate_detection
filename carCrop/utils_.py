from PIL import Image
import torch
import glob
import torchvision.transforms.v2.functional as F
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

def quarterCrop(img, topleft, margin):
    sh=img.shape
    cropImage=F.crop(
        inpt=img,
        top=round(sh[1]*topleft[1]),
        left=round(sh[2]*topleft[0]),
        height=round(sh[1]*(0.5+margin)),
        width=round(sh[2]*(0.5+margin))
    )
    return cropImage


def isOverlapping(crop_box, obj_box):
    """
    crop_box: (crop_x1, crop_y1, crop_x2, crop_y2) - 자를 이미지의 절대 좌표
    obj_box: (obj_x1, obj_y1, obj_x2, obj_y2) - 번호판의 절대 좌표
    
    return: 겹치면 잘라진 형태의 [x1, y1, x2, y2] 반환, 안 겹치면 None 반환
    """
    c_x1, c_y1, c_x2, c_y2 = crop_box
    o_x1, o_y1, o_x2, o_y2 = obj_box

    inter_x1 = max(c_x1, o_x1)
    inter_y1 = max(c_y1, o_y1)
    inter_x2 = min(c_x2, o_x2)
    inter_y2 = min(c_y2, o_y2)

    if inter_x1 < inter_x2 and inter_y1 < inter_y2:
        return [inter_x1, inter_y1, inter_x2, inter_y2]
    
    return None