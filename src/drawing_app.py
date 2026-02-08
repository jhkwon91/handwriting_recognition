import cv2
import numpy as np

# 사용자 인터페이스를 위한 클래스
class DrawingApp:
    def __init__(self):
        # 화면 크기 설정
        self.width = 280
        self.height = 280
        # 마우스 입력을 위한 변수
        self.drawing = False
        self.last_x = -1
        self.last_y = -1
        # 이미지 배열 초기화
        self.img = np.zeros((self.height, self.width), dtype=np.uint8)
        print(f"DrawingApp initialized with image shape: {self.img.shape}")
        
    # 마우스 이벤트 핸들러
    def mouse_event(self, event, x, y, flags, param):
        # 마우스 왼쪽 버튼이 눌렸을 때
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.last_x = x
            self.last_y = y
        # 마우스를 움직일 때
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                # 선을 그림
                cv2.line(self.img, (self.last_x, self.last_y), (x, y), 255, 5)
                self.last_x = x
                self.last_y = y
        # 마우스 왼쪽 버튼이 떼어졌을 때
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.last_x = -1
            self.last_y = -1
            
    # 이미지 초기화
    def clear_image(self):
        self.img = np.zeros((self.height, self.width), dtype=np.uint8)
        
    # 이미지 반환
    def get_image(self):
        return self.img

# 메인 함수
def main():
    # DrawingApp 클래스 생성
    app = DrawingApp()
    
    # OpenCV 윈도우 생성
    cv2.namedWindow('Drawing App')
    # 마우스 이벤트 핸들러 설정
    cv2.setMouseCallback('Drawing App', app.mouse_event)
    
    print("손글씨를 입력하세요. 'c' 키를 누르면 이미지가 초기화됩니다.")
    print("ESC 키를 누르면 종료됩니다.")
    
    while True:
        # 현재 이미지를 복사하여 표시
        img_display = app.get_image().copy()
        # 화면에 표시
        cv2.imshow('Drawing App', img_display)
        
        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        # 'c' 키를 누르면 이미지 초기화
        if key == ord('c'):
            app.clear_image()
        # ESC 키를 누르면 종료
        elif key == 27:
            break
            
    # 윈도우 닫기
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()