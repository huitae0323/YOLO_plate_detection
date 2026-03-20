from ultralytics import YOLO
import torch

model = YOLO('/home/lht/YOLO/quarter/runs/detect/train/weights/last.pt')

print("="*30)
print("시작")
model.train(resume=True,
            data    ='/home/lht/YOLO/quarter/qdataset.yaml')
# train_results = model.train(
#     data    ='qdataset.yaml', 
#     epochs  =50,
#     patience=10, 
#     imgsz   =640,
#     device  =[1, 2, 3],
#     lr0     =0.01,
#     lrf     =0.01
# )

print("="*30)
print("훈련 종료")