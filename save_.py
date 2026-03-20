import os

# def simple_move(src_dir, dest_dir, keyword):
#     # 1. 목적지 폴더가 없으면 새로 만듭니다.
#     if not os.path.exists(dest_dir):
#         os.makedirs(dest_dir)

#     # 2. 출발지 폴더의 파일 목록을 하나씩 확인합니다.
#     for filename in os.listdir(src_dir):
#         # 3. 파일 이름에 특정 문자열이 포함되어 있는지 확인합니다.
#         if keyword in filename:
#             src_path = os.path.join(src_dir, filename)
#             dest_path = os.path.join(dest_dir, filename)

#             # 4. 파일인 경우에만 이동(이름 변경)을 실행합니다.
#             if os.path.isfile(src_path):
#                 os.rename(src_path, dest_path)
#                 print(f"이동 완료: {filename}")

# # --- 사용 예시 ---
# # 'data' 폴더에서 'result'라는 글자가 들어간 파일을 'backup' 폴더로 이동
# simple_move("/home/lht/yolo/Basic", "/mnt/hdd_6tb/LHT/backup", ".")


import shutil
for f in os.listdir("/home/lht/yolo"):
    dest_dir="/mnt/hdd_6tb/LHT/backup"
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
    shutil.move(f, dest_dir)