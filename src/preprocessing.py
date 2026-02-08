import cv2
import numpy as np
from PIL import Image

# 손글씨 데이터 전처리를 위한 클래스
class Preprocessor:
    def __init__(self):
        # 이미지 크기 설정
        self.target_size = (28, 28)
        
    # 이미지 전처리
    def preprocess_image(self, image):
       """
       입력된 이미지를 전처리합니다.
       :param image: 입력 이미지 (numpy array)
       :return: 전처리된 이미지
       """
       print(f"Input image shape: {image.shape}")
       print(f"Input image dtype: {image.dtype}")
       
       # Ensure image is 2D (grayscale)
       print(f"Input image shape before processing: {image.shape}")
       print(f"Input image dtype before processing: {image.dtype}")
       
       # Handle different input types
       if len(image.shape) == 3:
           # Convert BGR to grayscale if needed
           if image.shape[2] == 3:
               image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
           elif image.shape[2] == 4:
               # Handle RGBA images
               image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
           else:
               raise ValueError(f"Unexpected image shape: {image.shape}")
       elif len(image.shape) == 2:
           # Already grayscale - ensure it's uint8
           if image.dtype != np.uint8:
               print(f"Warning: Converting image dtype from {image.dtype} to uint8")
               image = image.astype(np.uint8)
           pass
       else:
           raise ValueError(f"Unexpected image shape: {image.shape}")
            
       # 이미지를 반전 (검은색 배경, 흰색 글씨)
       image = cv2.bitwise_not(image)
            
       # 이미지를 리사이즈
       image = cv2.resize(image, self.target_size)
        
       # 이미지를 0-1 범위로 정규화
       image = image.astype(np.float32) / 255.0
        
       # 이미지를 4차원으로 변환 (batch_size, height, width, channels)
       image = np.expand_dims(image, axis=0)
       image = np.expand_dims(image, axis=-1)
        
       print(f"Output image shape: {image.shape}")
       print(f"Output image dtype: {image.dtype}")
       print(f"Output image min value: {np.min(image)}")
       print(f"Output image max value: {np.max(image)}")
       return image
    
    # 이미지 저장
    def save_image(self, image, path):
        """
        이미지를 파일로 저장합니다.
        :param image: 저장할 이미지
        :param path: 저장할 경로
        """
        # 이미지를 PIL 이미지로 변환
        pil_image = Image.fromarray((image * 255).astype(np.uint8))
        # 이미지 저장
        pil_image.save(path)

# 메인 함수
def main():
    # Preprocessor 클래스 생성
    preprocessor = Preprocessor()
    
    # 예시 이미지 생성 (실제로는 사용자 입력 이미지를 사용)
    example_image = np.random.randint(0, 255, (280, 280), dtype=np.uint8)
    
    # 이미지 전처리
    processed_image = preprocessor.preprocess_image(example_image)
    
    print("이미지 전처리가 완료되었습니다.")
    print(f"전처리된 이미지 크기: {processed_image.shape}")

if __name__ == "__main__":
    main()