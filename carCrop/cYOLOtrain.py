from ultralytics import YOLO
import torch

model = YOLO('yolo11n.pt')

print("="*30)
print("시작")
train_results = model.train(
    data    ='/home/lht/YOLO/carCrop/cdataset.yaml', 
    epochs  =50,
    patience=10, 
    imgsz   =640,
    device  ='0',
    lr0     =0.01,
    lrf     =0.01
)

print("="*30)
print("훈련 종료")