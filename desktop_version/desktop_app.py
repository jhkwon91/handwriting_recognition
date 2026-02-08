#!/usr/bin/env python3
"""
Desktop version of the handwriting recognition system.
This file serves as the entry point for the desktop application.
"""

import sys
import os

# Add the src directory to the path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.drawing_app import DrawingApp
from src.preprocessing import Preprocessor
from src.recognition_model import RecognitionModel
import cv2
import numpy as np

class HandwritingRecognitionSystem:
    def __init__(self):
        # DrawingApp 초기화
        self.drawing_app = DrawingApp()
        # Preprocessor 초기화
        self.preprocessor = Preprocessor()
        # RecognitionModel 초기화
        self.model = RecognitionModel()
        
        # Try to load a pre-trained model
        try:
            self.model.load_model('handwriting_recognition/models/mnist_model.h5')
            print("Pre-trained model loaded successfully!")
        except Exception as e:
            print(f"Could not load pre-trained model: {e}")
            print("Using untrained model - recognition may not work properly")
        
    # 시스템 실행
    def run(self):
        # OpenCV 윈도우 생성
        cv2.namedWindow('Handwriting Recognition System')
        # 마우스 이벤트 핸들러 설정
        cv2.setMouseCallback('Handwriting Recognition System', self.drawing_app.mouse_event)
        
        print("손글씨를 입력하세요. 'c' 키를 누르면 이미지가 초기화됩니다.")
        print(" 'r' 키를 누르면 입력된 숫자를 인식합니다.")
        print("ESC 키를 누르면 종료됩니다.")
        
        while True:
            # 현재 이미지를 복사하여 표시
            img_display = self.drawing_app.get_image().copy()
            # 화면에 표시
            cv2.imshow('Handwriting Recognition System', img_display)
            
            # 키 입력 처리
            key = cv2.waitKey(1) & 0xFF
            # 'c' 키를 누르면 이미지 초기화
            if key == ord('c'):
                self.drawing_app.clear_image()
            # 'r' 키를 누르면 숫자 인식
            elif key == ord('r'):
                # 입력된 이미지를 가져옴
                input_image = self.drawing_app.get_image()
                # 이미지 전처리
                processed_image = self.preprocessor.preprocess_image(input_image)
                # 숫자 인식
                prediction = self.model.predict(processed_image)
                print(f"인식된 숫자: {prediction}")
            # ESC 키를 누르면 종료
            elif key == 27:
                break
                
        # 윈도우 닫기
        cv2.destroyAllWindows()

# 메인 함수
def main():
    # HandwritingRecognitionSystem 클래스 생성
    system = HandwritingRecognitionSystem()
    # 시스템 실행
    system.run()

if __name__ == "__main__":
    main()