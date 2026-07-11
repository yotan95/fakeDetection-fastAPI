import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, ViTForImageClassification, ViTConfig
import face_recognition
import numpy as np
import yt_dlp
import os
import json
from datetime import datetime

count = 0

def __init_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def __init_config_dict(config_dict):
    return ViTConfig.from_dict(config_dict)

def __init_porocessor(model_name):
    return AutoProcessor.from_pretrained(model_name)
    
def __init_model():
    device = __init_device()
    print("[DEBUG] 모델 초기화 시작...")
    
    # best.pth 파일 로드
    if os.path.exists("./modules/models/best.pth"):
        print("[DEBUG] best6.pth 파일을 로드합니다.") 
        checkpoint = torch.load("./modules/models/best.pth", map_location=torch.device('cpu'))
    else :
        print('check pht file.')
    
    processor = __init_porocessor("Hemg/AI-VS-REAL-IMAGE-DETECTION")
    print("[DEBUG] 프로세서 초기화 완료.")
    # 저장된 config 딕셔너리를 ViTConfig 객체로 변환
    config_dict = checkpoint['config']
    
    config = __init_config_dict(config_dict)
    print("[DEBUG] 모델 설정 완료.") 
    # config로 모델 초기화
    model = ViTForImageClassification(config).to(device)
    print("[DEBUG] 모델 초기화 완료.")  
    # 가중치 로드
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()
    print("[DEBUG] 모델 가중치 로드 완료.")
    anot = {'device' : device,
             'model' : model,
             'processor' : processor}
    
    return anot
    


def __detect_and_crop_faces(image):
    """
    이미지에서 얼굴을 감지하고, 각 얼굴을 크롭하여 리스트로 반환합니다.
    """
    face_locations = face_recognition.face_locations(image)
    cropped_faces = []
    for face_location in face_locations:
        top, right, bottom, left = face_location
        face_image = image[top:bottom, left:right]
        face_image = Image.fromarray(face_image)
        cropped_faces.append(face_image)
    return cropped_faces, face_locations

def __classify_image(model, image, processor, device):
    """
    이미지를 분류합니다. 얼굴이 감지되지 않으면 전체 이미지를 사용하여 판단합니다.
    """
    cropped_faces, face_locations = __detect_and_crop_faces(image)

    if not cropped_faces:
        # 얼굴이 감지되지 않으면 전체 이미지를 사용
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs).logits
            predictions = torch.argmax(outputs, dim=1)
            return "fake" if predictions.item() == 1 else "real", None  # 1: Fake, 0: Real
    else:
        # 얼굴이 감지되면 각 얼굴을 분류
        fake_faces = []
        for face, location in zip(cropped_faces, face_locations):
            inputs = processor(images=face, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs).logits
                predictions = torch.argmax(outputs, dim=1)
                if predictions.item() == 1:  # 1: Fake
                    fake_faces.append(location)
        return "fake" if fake_faces else "real", fake_faces

def __get_stream_url(url):
    """
    YouTube URL에서 실제 스트리밍 URL을 추출합니다.
    """
    print("[DEBUG] 스트리밍 URL 추출 시작...")
    ydl_opts = {
        'format': 'best',
        'quiet': True,
    }
    try: #나중에 try except 삭제제    
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info_dict = ydl.extract_info(url, download=False)
            print(f"[DEBUG] 스트리밍 URL 추출 완료: {info_dict['url']}")
            return info_dict['url']
    except Exception as e:
        print(f"[DEBUG] 스트리밍 URL 추출 중 오류 발생: {e}")  # 디버깅 메시지
        return None
def _process_streaming_video( model, device, processor, stream_url, fps_ratio=1, start_time=30):
    """
    스트리밍 URL에서 비디오를 처리합니다.
    :param stream_url: 스트리밍 URL
    :param fps_ratio: 1초당 추출할 프레임 수
    :param start_time: 비디오 처리 시작 시간 (초 단위)
    """
    print("[DEBUG] 비디오 처리 시작...") 
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        print("스트리밍 비디오를 열 수 없습니다.")
        return

    # 비디오의 시작 시간을 start_time(초)으로 설정
    cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)  # 밀리초 단위로 변환

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps / fps_ratio) if fps_ratio != 0 else 1

    frame_count = 0
    fake_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # fps_ratio에 따라 프레임 추출
        if frame_count % frame_interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result, _ = __classify_image(model=model, image=frame_rgb, processor= processor, device=device)
            if result == "fake":
                fake_count += 1

        frame_count += 1

    cap.release()

    # 결과 출력
    if frame_count == 0 or frame_interval == 0:
        print("비디오 처리 중 오류가 발생했습니다.")
    else:
        total_frames = frame_count // frame_interval
        fake_percentage = (fake_count / total_frames) * 100 if total_frames != 0 else 0
    print(f"[DEBUG] 비디오 처리 완료. 가짜 비율: {fake_percentage}%") 
    return fake_percentage

def get_url(url):
    global count
    print("[DEBUG] get_url 함수 시작...") 
    anot = __init_model()
    if anot is None:
        print("모델 초기화 실패. best6.pth 파일을 확인하세요.")
        return  # 모델 초기화 실패 시 종료
    model = anot.get('model')
    device = anot.get('device')
    processor = anot.get('processor')
    
    stream_url = __get_stream_url(url)
    if not stream_url:
        print("[DEBUG] 스트리밍 URL을 가져오지 못했습니다.")  # 디버깅 메시지
        return
    
    # 스트리밍 비디오 처리 (30초 이후부터 처리)
    percentage = _process_streaming_video(stream_url = stream_url, fps_ratio=1, start_time=30, model = model, device= device, processor = processor)
    print(f"[DEBUG] 가짜 비율: {percentage}%")
    # datetime 객체를 문자열로 변환 /datetime 객체를 JSON으로 직렬화 할 수 X, Json은 datetime 지원x ->datetime객체를 문자열로 변환한 후 Json으로 저장해야함함
    complete_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    dic = {'result' : percentage,
           'url' : stream_url,
           'complete_time' : complete_time_str}
    
    if not os.path.exists('./json'):
        os.makedirs('./json', exist_ok=True)
    
    with open(f'./json/deapfake{count}.json','w') as f:
        count +=1
        json.dump(dic, f,indent = 4, ensure_ascii = True)
    print("[DEBUG] 결과가 JSON 파일로 저장되었습니다.")



if __name__ == "__main__":
    # 테스트할 YouTube URL
    test_url = "https://www.youtube.com/watch?v=Awex5glrD7M"  # 여기에 실제 YouTube URL을 입력하세요
    get_url(test_url)