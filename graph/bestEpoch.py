import pandas as pd

def get_best_epoch_metrics(csv_path):
    # 1. results.csv 파일 불러오기
    df = pd.read_csv(csv_path)
    
    # 2. YOLO CSV 특유의 컬럼명 앞 공백 제거 (매우 중요!)
    df.columns = df.columns.str.strip()
    
    # 3. YOLO 공식 Fitness 점수 계산
    # 공식: Fitness = 0.1 * mAP@0.5 + 0.9 * mAP@0.5:0.95
    df['fitness'] = (df['metrics/mAP50(B)'] * 0.1) + (df['metrics/mAP50-95(B)'] * 0.9)
    
    # 4. Fitness 점수가 가장 높은 행(Epoch)의 인덱스 찾기
    best_idx = df['fitness'].idxmax()
    best_data = df.iloc[best_idx]
    
    # 5. 결과 출력
    epoch_num = int(best_data['epoch'])
    print(f"🌟 최고 성능(best.pt)을 기록한 Epoch: {epoch_num}")
    print("-" * 30)
    print(f"📌 [성능 지표]")
    print(f"  - mAP@0.5      : {best_data['metrics/mAP50(B)']:.4f}")
    print(f"  - mAP@0.5:0.95 : {best_data['metrics/mAP50-95(B)']:.4f}")
    print(f"  - Precision    : {best_data['metrics/precision(B)']:.4f}")
    print(f"  - Recall       : {best_data['metrics/recall(B)']:.4f}")
    print(f"\n📉 [검증 손실(Validation Loss)]")
    print(f"  - Box Loss     : {best_data['val/box_loss']:.4f}")
    print(f"  - Class Loss   : {best_data['val/cls_loss']:.4f}")
    print("-" * 30)
    
    return best_data

print(get_best_epoch_metrics("/home/lht/YOLO/results.csv"))