from cpath import pathLabel, pathProcLabel
import glob
import os
import json

from pathlib import Path

def count_files_with_string(target_path, search_str, recursive=False):
    path_obj = Path(target_path)
    
    if not path_obj.exists():
        print(f"에러: {target_path}")
        return 0

    # 패턴 설정: recursive가 True면 '**/*', 아니면 '*'
    pattern = f"**/*{search_str}*" if recursive else f"*{search_str}*"
    
    # generator를 사용하여 메모리 효율적으로 카운트
    # (리스트를 통째로 만들지 않고 하나씩 세기 때문에 속도가 빠름)
    count = sum(1 for file in path_obj.glob(pattern) if file.is_file())
    
    return count

# --- 사용 예시 ---
# 1. 현재 폴더에서 'license'가 들어간 파일 개수 (하위 폴더 제외)
