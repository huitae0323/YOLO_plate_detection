import glob
import os

# print(len(os.listdir("/mnt/hdd_6tb_sdc/LHT/processed_original/labels/train/")))

# labelTrainPath="/mnt/hdd_6tb_sdc/LHT/processed_original/labels/train/"
# labelTrain=sorted(os.listdir(labelTrainPath))

# labelValidPath="/mnt/hdd_6tb_sdc/LHT/processed_original/labels/valid/"
# labelValid=sorted(os.listdir(labelValidPath))

# import os

# patht="/mnt/hdd_6tb_sdc/LHT/processed_original/labels/train/"

# for filename in labelTrain:
#     old_file = os.path.join(patht, filename)
    
#     # 새 이름 결정 (원하는 규칙으로 수정)
#     new_name = filename.replace('plotted', 'image') 
#     new_file = os.path.join(patht, new_name)
    
#     # 이름 변경 실행
#     os.rename(old_file, new_file)
#     print(f"변경 완료: {filename} -> {new_name}")

# print("모든 작업이 완료되었습니다.")



path="/mnt/hdd_6tb_sdc/LHT/carImage/Training/01.원천데이터/"
p=sorted(glob.glob(path+"*.jpg", recursive=True))
for f in p:
    os.remove(f)



import zipfile
import os
from pathlib import Path

# 현재 폴더 이하의 모든 zip 파일을 탐색
for zip_path in Path('/mnt/hdd_6tb_sdc/LHT/carImage/Training/01.원천데이터/').rglob('*.zip'):
    # 시스템에서 생성된 숨김 파일(._test.zip 등)은 미리 제외
    if zip_path.name.startswith('.'):
        continue
        
    target_dir = zip_path.parent
    
    try:
        # zip 파일 열기 시도
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(target_dir)
            print(f"✅ 압축 해제 성공: {zip_path}")
            
    except zipfile.BadZipFile:
        # 파일이 손상되었거나 ZIP 형식이 아닐 때 발생하는 예외 처리
        print(f"❌ 손상된 파일 건너뜀: {zip_path} (BadZipFile)")
        continue # 다음 파일로 이동
        
    except Exception as e:
        # 그 외 발생할 수 있는 기타 에러(권한 등) 처리
        print(f"⚠️ 기타 에러 발생 ({zip_path}): {e}")
        continue

print("\n" + "="*50)
print("모든 압축 해제 프로세스가 완료되었습니다.")
print("="*50)

print("끗")