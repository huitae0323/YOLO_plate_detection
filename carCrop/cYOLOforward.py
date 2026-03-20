import torch
from ultralytics import YOLO
import glob
import json
from utils_ import resShape
from PIL import Image, ImageFile

modelPath="/home/lht/YOLO/runs/detect/train/weights/best.pt"#경로 꼭 넣기
testImage="/mnt/hdd_6tb_sdc/LHT/processed_original/images/train/"

model = YOLO(modelPath)

inference=model.predict(
    source=testImage,
    conf=0.25,
    iou=0.4,
    imgsz=640,
    device='0',
    save=True,
    project="/mnt/hdd_6tb_sdc/LHT/cropImage",
    name='train',
    save_txt=True,
    show_labels=False
)

print("="*100)
print("추론 완료")
print("="*100)