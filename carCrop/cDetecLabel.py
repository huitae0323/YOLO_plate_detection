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
        fileName=f"images{i+1}.txt"
        with open(fp, 'r') as f:
            j=json.load(f)

        lengthRaw=j["Raw Data Info"]["resolution"]
        try:
            shape=[int(x.strip()) for x in lengthRaw.split(',')]
        except:
            breakpoint()

        annoData=j["Learning Data Info"]["annotations"]

        for aD in annoData:
            cropData=aD["coord"]
            boxs=[]
            try:
                boxs=[round(d) for d in cropData]
            except:
                cropDataAst=ast.literal_eval(cropData)
                boxs=[round(d) for d in cropDataAst]
            resBoxs=bboxProc(boxs, shape)
            with open(savePath+fileName, 'w') as f:
                f.write(f"0 {resBoxs[0]} {resBoxs[1]} {resBoxs[2]} {resBoxs[3]}\n")
        if i%1000==0: print(f"{len(filePath)} 개 중 {i+1} 장 완료")

print("===========시작1============")
# procLabel(labelTrain, pathProcLabel+"train/")
# print("==========끝============")
# print("===========시작2============")
procLabel(label, "/mnt/hdd_6tb_sdc/LHT/carImage/labels/")
print("==========끝============")

# from path import pathTestLabel
# testLabelPath=glob.glob(pathTestLabel+"**/*.json", recursive=True)
# testLabelSavePath="/mnt/hdd_6tb/LHT/testImage/testLabel/"
# procLabel(testLabelPath, testLabelSavePath)