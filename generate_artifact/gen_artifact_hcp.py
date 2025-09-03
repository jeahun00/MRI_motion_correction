import os
import cv2
import numpy as np
import argparse # argparse 라이브러리 import

def create_motion_artifacts(path_free, path_corrupted):
    """
    모션이 없는 PNG 이미지에 인공적인 모션 아티팩트를 추가하여 저장합니다.

    Args:
        path_free (str): 원본(모션 없는) 이미지들이 있는 경로.
        path_corrupted (str): 모션이 추가된 이미지를 저장할 경로.
    """
    # 입력 경로가 존재하는지 확인
    if not os.path.isdir(path_free):
        print(f"오류: 입력 경로 '{path_free}'를 찾을 수 없습니다.")
        return

    # 결과 저장 경로가 없으면 생성
    if not os.path.exists(path_corrupted):
        os.makedirs(path_corrupted)

    # 서브젝트(하위 폴더) 리스트 가져오기
    list_sub = [d for d in os.listdir(path_free) if os.path.isdir(os.path.join(path_free, d))]
    
    for sub_name in list_sub:
        path_free_sub = os.path.join(path_free, sub_name)
        path_corrupted_sub = os.path.join(path_corrupted, sub_name)
        
        # 서브젝트별 결과 저장 경로가 없으면 생성
        if not os.path.exists(path_corrupted_sub):
            os.makedirs(path_corrupted_sub)
        
        print(f"Processing subject: {sub_name}")
        
        # 슬라이스(이미지 파일) 리스트 가져오기
        list_slice = [f for f in os.listdir(path_free_sub) if f.lower().endswith('.png')]
        
        for slice_name in list_slice:
            # 원본 이미지 파일 경로
            file_path_in = os.path.join(path_free_sub, slice_name)
            
            # 모션 없는 이미지 불러오기 (그레이스케일)
            free_img = cv2.imread(file_path_in, cv2.IMREAD_GRAYSCALE)
            if free_img is None:
                print(f"Warning: Could not read image {file_path_in}. Skipping.")
                continue
            
            # 계산을 위해 float 타입으로 변환
            free_img = free_img.astype(np.float32)
            nY, nX = free_img.shape
            
            # 모션 없는 이미지의 k-space
            free_k = np.fft.fftshift(np.fft.fft2(free_img))
            
            # 모션 손상된 이미지의 k-space 초기화
            corrupted_k = np.zeros((nY, nX), dtype=np.complex64)
            
            # 각 k-space 라인별로 모션 적용
            for n in range(nY):
                p_tx = np.random.rand()
                p_ty = np.random.rand()
                p_r = np.random.rand()
                
                delta_x, delta_y, ang = 0.0, 0.0, 0.0
                
                if p_tx > 0.75:
                    delta_x = np.random.uniform(-14, 14)
                if p_ty > 0.75:
                    delta_y = np.random.uniform(-7, 7)
                if p_r > 0.75:
                    ang = np.random.uniform(-2, 2)
                
                center = (nX // 2, nY // 2)
                M = cv2.getRotationMatrix2D(center, ang, 1.0)
                M[0, 2] += delta_x
                M[1, 2] += delta_y
                
                tmp_img = cv2.warpAffine(free_img, M, (nX, nY), flags=cv2.INTER_LINEAR)
                tmp_k = np.fft.fftshift(np.fft.fft2(tmp_img))
                corrupted_k[n, :] = tmp_k[n, :]

            # 모션 없는 중앙 영역 (k-space 중심부 10%)
            lines = round(0.1 * nY)
            s = round((nY - lines) / 2)
            e = s + lines
            corrupted_k[s:e, :] = free_k[s:e, :]
            
            # 이미지 공간으로 역변환
            img_corrupted = np.real(np.fft.ifft2(np.fft.ifftshift(corrupted_k)))
            
            # PNG로 저장하기 위해 0-255 범위로 정규화
            min_val, max_val = np.min(img_corrupted), np.max(img_corrupted)
            if max_val > min_val:
                img_normalized = (img_corrupted - min_val) / (max_val - min_val)
            else:
                img_normalized = np.zeros_like(img_corrupted)
            img_uint8 = (img_normalized * 255).astype(np.uint8)
            
            # 결과 이미지 파일 저장
            file_path_out = os.path.join(path_corrupted_sub, slice_name)
            cv2.imwrite(file_path_out, img_uint8)
            
    print("Processing complete.")

if __name__ == '__main__':
    # 1. Argument Parser 객체 생성
    parser = argparse.ArgumentParser(description="PNG 이미지에 인공적인 모션 아티팩트를 추가합니다.")
    
    # 2. Argument 정의
    parser.add_argument('-i', '--input', type=str, required=True, 
                        help="모션 없는 원본 이미지가 있는 입력 디렉토리 경로")
    parser.add_argument('-o', '--output', type=str, required=True, 
                        help="모션이 추가된 이미지를 저장할 출력 디렉토리 경로")
    
    # 3. Argument 파싱
    args = parser.parse_args()
    
    # 4. 파싱된 인자를 사용하여 메인 함수 호출
    create_motion_artifacts(args.input, args.output)
    
    
"""
python generate_motion.py --input ./motion_free_data --output ./motion_corrupted_data
"""