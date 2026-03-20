from path import pathTrain, pathValid, pathProcLabel
import torch
import glob
import os
import json
from utils_ import bboxProc, pathMatching

labelTestPath="/mnt/hdd_6tb_sdc/YOLO_Object_Detection_Dataset/Test/labels/**/*.json"
labelTest=sorted(glob.glob(labelTestPath, recursive=True))

def procLabel(filePath, savePath):
    for i, fp in enumerate(filePath):
        fileName=f"image{i+1}.txt"
        with open(fp, 'r') as f:
            j=json.load(f)
        plateData=j["Learning_Data_Info"]["annotations"][0]["license_plate"]
        bboxs=[]
        lengthRaw=j["Raw_Data_Info"]["resolution"]
        shape=[]
        try:
            shape=[int(x.strip()) for x in lengthRaw.split(',')]
        except:
            if type(lengthRaw)==list: shape=[int(x.strip()) for x in lengthRaw]
            else: breakpoint()
        for d in plateData:
            bboxRaw=d["bbox"]
            bbox=bboxProc(bboxRaw, shape)
            bboxs.append(bbox)
        with open(savePath+fileName, 'w') as f:
            for bbx in bboxs:
                f.write(f"0 {bbx[0]} {bbx[1]} {bbx[2]} {bbx[3]}\n")

print("===========시작1============")
procLabel(labelTest, "/mnt/hdd_6tb_sdc/LHT/testImage/labels/")

# from path import pathTestLabel
# testLabelPath=glob.glob(pathTestLabel+"**/*.json", recursive=True)
# testLabelSavePath="/mnt/hdd_6tb/LHT/testImage/testLabel/"
# procLabel(testLabelPath, testLabelSavePath)