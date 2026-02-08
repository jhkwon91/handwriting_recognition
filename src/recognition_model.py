import os
# Disable Metal plugin to avoid compatibility issues on macOS
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# 손글씨 숫자 인식 모델을 위한 클래스
class RecognitionModel:
    def __init__(self):
        # 모델 생성
        self.model = self._build_model()
        
    # 모델 구조 정의
    def _build_model(self):
        """
        모델 구조를 정의합니다.
        :return: 모델
        """
        # 입력 레이어
        inputs = keras.Input(shape=(28, 28, 1))
        
        # 컨볼루션 레이어
        x = layers.Conv2D(32, 3, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(32, 3, activation='relu')(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(64, 3, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, 3, activation='relu')(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
        
        # 평평화
        x = layers.Flatten()(x)
        
        # 완전 연결 레이어
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        # 출력 레이어
        outputs = layers.Dense(10, activation='softmax')(x)
        
        # 모델 생성
        model = keras.Model(inputs, outputs)
        
        # 모델 컴파일
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Debug: Print model summary
        print("Model architecture:")
        model.summary()
        
        return model
    
    # 모델 학습
    def train(self, x_train, y_train, x_test, y_test, epochs=5):
        """
        모델을 학습시킵니다.
        :param x_train: 학습 데이터
        :param y_train: 학습 레이블
        :param x_test: 테스트 데이터
        :param y_test: 테스트 레이블
        :param epochs: 학습 에포크 수
        """
        # 모델 학습
        self.model.fit(
            x_train, y_train,
            epochs=epochs,
            validation_data=(x_test, y_test)
        )
        
    # 모델 저장
    def save_model(self, path):
        """
        모델을 파일로 저장합니다.
        :param path: 저장할 경로
        """
        self.model.save(path)
        
    # 모델 불러오기
    def load_model(self, path):
        """
        모델을 파일에서 불러옵니다.
        :param path: 불러올 경로
        """
        self.model = keras.models.load_model(path)
        
    # 모델 예측
    def predict(self, image):
        """
        입력된 이미지를 예측합니다.
        :param image: 입력 이미지
        :return: 예측 결과
        """
        # 예측
        prediction = self.model.predict(image)
        # 예측 결과 반환
        return np.argmax(prediction)

# 메인 함수
def main():
    # RecognitionModel 클래스 생성
    model = RecognitionModel()
    
    print("모델 구조:")
    model.model.summary()

if __name__ == "__main__":
    main()