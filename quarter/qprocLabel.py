from qpath import pathTrain, pathValid, pathProcLabel
import torch
import glob
import os
import json
from utils_ import bboxProc, pathMatching, isOverlapping

labelTrainPath=pathTrain+"**/*.json"
labelValidPath=pathValid+"**/*.json"

labelTrain=sorted(glob.glob(labelTrainPath, recursive=True))
labelValid=sorted(glob.glob(labelValidPath, recursive=True))

print("=================라벨 정렬 끗============")


margin=0.2
topLeft=[(0, 0), (0.5-margin, 0), (0, 0.5-margin), (0.5-margin, 0.5-margin)]

def procLabel(filePath, savePath):
    for i, fp in enumerate(filePath):
        with open(fp, 'r') as f:
            j=json.load(f)
        plateData=j["Learning_Data_Info"]["annotations"][0]["license_plate"]
        lengthRaw=j["Raw_Data_Info"]["resolution"]
        shape=[int(x.strip()) for x in lengthRaw.split(',')]
        for n in range(4):
            fileName=f"image_{i+1}_{n}.txt"
            x1=round(shape[0]*topLeft[n][0])
            y1=round(shape[1]*topLeft[n][1])
            x2=x1+round(shape[0]*(0.5+margin))
            y2=y1+round(shape[1]*(0.5+margin))
            bboxs=[]
            shapeQuarter=[x2-x1,y2-y1]
            for d in plateData:
                bboxRaw = d["bbox"].copy()
                o_x1 = d["bbox"][0]
                o_y1 = d["bbox"][1]
                o_x2 = o_x1 + d["bbox"][2]
                o_y2 = o_y1 + d["bbox"][3]
                clipped_box = isOverlapping([x1, y1, x2, y2], [o_x1, o_y1, o_x2, o_y2])
                if clipped_box is not None:
                    new_x_min = clipped_box[0] - x1
                    new_y_min = clipped_box[1] - y1
                    new_width = clipped_box[2] - clipped_box[0]
                    new_height = clipped_box[3] - clipped_box[1]
                    bboxRaw_clipped = [new_x_min, new_y_min, new_width, new_height]
                    bbox = bboxProc(bboxRaw_clipped, shapeQuarter)
                    bboxs.append(bbox)
            with open(savePath+fileName, 'w') as f:
                for bbx in bboxs:
                    f.write(f"0 {bbx[0]} {bbx[1]} {bbx[2]} {bbx[3]}\n")
            if i%1000==0: print(f"{len(filePath)*4} 개 중 {i+1} 장 완료")

print("===========시작1============")
procLabel(labelTrain, pathProcLabel+"train/")
print("==========끝============")
print("===========시작2============")
procLabel(labelValid, pathProcLabel+"valid/")
print("==========끝============")

# from path import pathTestLabel
# testLabelPath=glob.glob(pathTestLabel+"**/*.json", recursive=True)
# testLabelSavePath="/mnt/hdd_6tb/LHT/testImage/testLabel/"
# procLabel(testLabelPath, testLabelSavePath)