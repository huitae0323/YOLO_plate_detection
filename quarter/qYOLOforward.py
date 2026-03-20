import torch
from ultralytics import YOLO
from qpath import pathTestImage, pathTestLabel
import glob
import json
from utils_ import resShape
from PIL import Image, ImageFile

modelPath="/home/lht/YOLO/quarter/runs/detect/train/weights/best.pt"#경로 꼭 넣기
testImage="/mnt/hdd_6tb_sdc/LHT/testImage/images/"

model = YOLO(modelPath)

inference=model.predict(
    source=testImage,
    conf=0.25,
    iou=0.4,
    imgsz=640,
    device='0',
    save=True,
    save_txt=True,
    show_labels=False
)

print("="*100)
print("추론 완료")
print("="*100)