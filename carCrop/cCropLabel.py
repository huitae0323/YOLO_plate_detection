from cpath import pathLabel, pathProcLabel
import torch
import glob
import os
import json
from utils_ import bboxProc, pathMatching, isOverlapping
import ast

labelPath=pathLabel+"**/*.json"

label=sorted(glob.glob(labelPath, recursive=True))

print("=================라벨 정렬 끗============")

def procLabel(filePath, savePath):
    for i, fp in enumerate(filePath):
        fileName=f"boxCropLabel{i+1}.txt"
        with open(fp, 'r') as f:
            j=json.load(f)
        cropData=j["Learning Data Info"]["annotations"][0]["coord"]
        boxs=[]
        try:
            # boxs=[round(cropData[0]-(cropData[2]*0.5)), round(cropData[1]-(cropData[3]*0.5)), round(cropData[3]), round(cropData[2])]
            boxs=[round(i) for i in cropData]
        except:
            tboxs=ast.literal_eval(cropData)
            boxs=[round(i) for i in tboxs]
        with open(savePath+fileName, 'w') as f:
            f.write(f"0 {boxs[0]} {boxs[1]} {boxs[2]} {boxs[3]}\n")
        if i%1000==0: print(f"{len(filePath)} 개 중 {i+1} 장 완료")

print("===========시작1============")
# procLabel(labelTrain, pathProcLabel+"train/")
# print("==========끝============")
# print("===========시작2============")
procLabel(label, "/mnt/hdd_6tb_sdc/LHT/carImage/cropLabels/")
print("==========끝============")

# from path import pathTestLabel
# testLabelPath=glob.glob(pathTestLabel+"**/*.json", recursive=True)
# testLabelSavePath="/mnt/hdd_6tb/LHT/testImage/testLabel/"
# procLabel(testLabelPath, testLabelSavePath)