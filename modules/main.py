import _asyncio
import asyncio
from logging import log
from fastapi import FastAPI
import re
import yt_dlp
from transformers import pipeline, Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification, AutoProcessor, ViTForImageClassification, ViTConfig
from pydub import AudioSegment
import speech_recognition as sr
import google.generativeai as genai
from googlesearch import search
import base64
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
import numpy as np
from konlpy.tag import Okt
import numpy as np
import gensim
import kss
import torchaudio
import torch.nn.functional as F
import time
from datetime import datetime
import face_recognition
from PIL import Image
import cv2
import torch
import os
import json

# 모델 불러오고 시작
# word2vec bin 파일 경로
model_path = './models/GoogleNews-vectors-negative300.bin'
# bin 파일을 로드
word2vec_model = gensim.models.KeyedVectors.load_word2vec_format(model_path, binary=True)
# 형태소 분석기 초기화
okt = Okt()
# 불용어 사전 (주로 조사와 같은 불필요한 단어들)
stopwords = [
    '이', '가', '은', '는', '을', '를', '에', '와', '과', '으로', '도', '들', '하다', '에', '의', '있다', '없다',
    '한', '그', '수', '그것', '따라', '그러나', '그런', '말', '시작', '같다', '왜', '무엇', '어떻게', '여기', '이것',
    '저것', '또', '그러', '저', '그녀', '그가', '그러므로', '때문', '기타', '자신', '우리는', '저희', '이러한', '어떤',
    '그것', '싶다', '하려면', '하는', '않다', '것', '던'
]
sent_pipe = pipeline("text-classification", model="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual")
lstm_model = load_model('./models/best_model.keras')
count = 0
voice_model_path = "./models"
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(voice_model_path)
voice_model = Wav2Vec2ForSequenceClassification.from_pretrained(voice_model_path)
voice_model.eval()
torchaudio.set_audio_backend("PySoundFile")

# best.pth 파일 로드
if os.path.exists("./models/best.pth"):
    print("[DEBUG] best6.pth 파일을 로드합니다.") 
    checkpoint = torch.load("./models/best.pth", map_location=torch.device('cpu'))
else :
    print('check pht file.')

processor = AutoProcessor.from_pretrained("Hemg/AI-VS-REAL-IMAGE-DETECTION")
print("[DEBUG] 프로세서 초기화 완료.")
# 저장된 config 딕셔너리를 ViTConfig 객체로 변환
config_dict = checkpoint['config']

config = ViTConfig.from_dict(config_dict)
print("[DEBUG] 모델 설정 완료.") 
# config로 모델 초기화
model = ViTForImageClassification(config).to('cpu')
print("[DEBUG] 모델 초기화 완료.")  
# 가중치 로드
model.load_state_dict(checkpoint['model_state_dict'], strict=False)
model.eval()
stt_pipe = pipeline("automatic-speech-recognition", model="openai/whisper-base")
app = FastAPI()

# -----------------------------------------------------------------------------------
# 1. 유튜브 음원 추출
def youtube_download(url):
    match = re.search(r"v=([a-zA-Z0-9_-]+)", url)
    if match:
        video_id = match.group(1)
        url = "https://www.youtube.com/watch?v="+video_id
        ydl_opts = {
            # 'format': 'bestaudio/best',
            'format': 'worstaudio',
            'outtmpl': './voice/'+video_id+'.%(ext)s',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
                'preferredquality': '192',
            }],
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info_dict = ydl.extract_info(url, download=True)
            video_title = info_dict.get('title', None)
        return './voice/'+video_id+'.wav' ,video_title, video_id

# # 2. stt
def stt(wav_file_path):
    pred = stt_pipe(wav_file_path, return_timestamps=True)
    return pred['text']
# 2.1 stt
# def stt(wav_file_path):
#     recognizer = sr.Recognizer()
#     with sr.AudioFile(wav_file_path) as source:
#         audio_data = recognizer.record(source)
#         text = recognizer.recognize_google(audio_data, language="ko-KR")
#     return text
# 관련뉴스
def save_text_to_file(text, output_path="output.txt"):
    with open('./text/'+output_path, "w", encoding="utf-8") as file:
        file.write(text)

# 5. 텍스트 요약하기
def summarize_text_with_genai(api_key_file_path, text_file_path, summary_output_path="summary_gemini.txt"):
    # API 키 읽기
    with open(api_key_file_path, "r", encoding="utf-8") as api_file:
        api_key = api_file.read().strip()

    # GenAI API 구성
    genai.configure(api_key=api_key)

    # 모델 생성
    model = genai.GenerativeModel("gemini-1.5-flash")

    # 텍스트 파일 읽기
    with open(text_file_path, "r", encoding="utf-8") as txt_file:
        txt_data = txt_file.read()

    # 텍스트 데이터를 base64로 인코딩
    txt_data_base64 = base64.standard_b64encode(txt_data.encode('utf-8')).decode('utf-8')

    # 프롬프트 설정
    # prompt = "Summarize this document in one sentence"
    prompt = "이 문서를 한 문장으로 요약해 주세요"

    # API 요청 생성
    response = model.generate_content([{'mime_type': 'text/plain', 'data': txt_data_base64}, prompt])

    # 요약 결과 저장
    summary_text = response.text
    with open(summary_output_path, "w", encoding="utf-8") as summary_file:
        summary_file.write(summary_text)

    return summary_text

# 6. 요약 텍스트 기반으로 구글 뉴스 검색하기
def search_google_news(summary_text, max_results=5):
    query = summary_text + " site:news.google.com"
    search_results = list(search(query))
    return search_results[:max_results]

# 정규 표현식 전처리 함수
def preprocess_text(text):
    regex = r'[^0-9가-힣.\s]'  # 영어, 숫자, 한글, 마침표, 공백만 남기기
    processed_text = re.sub(regex, '', text)
    return processed_text

# 형태소 분석 후 불용어 제거 함수
def remove_stopwords(text):
    morphs = okt.nouns(text)  # 형태소 단위로 분리
    filtered_morphs = [word for word in morphs if word not in stopwords]  # 불용어를 제외한 단어들만 필터링
    return filtered_morphs

def sentiment(text, sent_pipe):
    sentences = kss.split_sentences(text)
    emotion = sent_pipe(sentences)

    label_mapping = {'negative': 1, 'neutral': 2, 'positive': 3}
    converted_data = [label_mapping[item['label']] for item in emotion]

    padded_polarities = pad_sequences([converted_data], padding='pre', maxlen=10)
    return padded_polarities

# 각 단어에 대한 벡터를 얻기 위한 함수
def get_word2vec_vector(word):
    try:
        return word2vec_model[word]
    except KeyError:
        return np.zeros(word2vec_model.vector_size)  # 단어가 없으면 0 벡터 반환

# `nouns` 데이터를 벡터화 (각 단어를 Word2Vec 벡터로 변환 후 평균을 취함)
def vectorize_nouns(nouns):
    word_vectors = [get_word2vec_vector(word) for word in nouns]
    if len(word_vectors) == 0:
        return np.zeros(word2vec_model.vector_size)
    return np.mean(word_vectors, axis=0)

def text_preprocessing(text):
    pre_text = preprocess_text(text)
    nouns_text = remove_stopwords(pre_text)
    vectorize_nouns_predict = vectorize_nouns(nouns_text)
    return pad_sequences([vectorize_nouns_predict], maxlen=300, padding='pre', dtype='float32')

# 오디오 파일 처리 함수
def preprocess_audio(file_path):
    audio, sr = torchaudio.load(file_path)
    # len(audio)이 2로 나와서 추가함 ************
    if audio.ndimension() > 1:
        audio = audio.mean(dim=0)
        
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
        audio = resampler(audio)
    audio = audio.squeeze().numpy()

    if len(audio) > 16000 * 10:
        audio = audio[:16000 * 10]
    else:
        audio = np.pad(audio, (0, 16000 * 10 - len(audio)), "constant")
    return audio
count = 0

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
    # anot = __init_model()
    # if anot is None:
    #     print("모델 초기화 실패. best6.pth 파일을 확인하세요.")
    #     return  # 모델 초기화 실패 시 종료
    # model = anot.get('model')
    # device = anot.get('device')
    # processor = anot.get('processor')
    
    stream_url = __get_stream_url(url)
    if not stream_url:
        print("[DEBUG] 스트리밍 URL을 가져오지 못했습니다.")  # 디버깅 메시지
        return
    
    # 스트리밍 비디오 처리 (30초 이후부터 처리)
    percentage = _process_streaming_video(stream_url = stream_url, fps_ratio=1, start_time=30, model = model, device= 'cpu', processor = processor)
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
    return percentage
# 딥보이스 사용할 파이프라인인
def predict_audio(file_path):
    audio = preprocess_audio(file_path)
    input_values = feature_extractor(audio, return_tensors="pt").input_values
    logits = voice_model(input_values).logits
    predicted_ids = np.argmax(logits[0].detach().numpy())
    # 소프트맥스 적용
    softmax_tensor = F.softmax(logits, dim=1)
    print(f"확률: {softmax_tensor[0][predicted_ids].item() * 100:.2f}%")
    # 1이면 fake 0이면 real
    print("예측 결과:", "fake" if predicted_ids == 1 else "real")
    # return softmax_tensor[0][predicted_ids].item() * 100, "fake" if predicted_ids == 1 else "real"
    return softmax_tensor[0][1].item() * 100, "fake" if predicted_ids == 1 else "real"

# 관련 뉴스 사용할 파이프라인인 
def find_news_pipeline(stt_text, video_id):
    print("관련뉴스 시작")
    save_text_to_file(stt_text, video_id+'.txt')
    summary_text = summarize_text_with_genai('api_key.txt', "./text/"+video_id+'.txt', './summary/'+video_id+'.txt')
    news_links = search_google_news(summary_text)
    print("관련 뉴스 끝")
    return news_links, summary_text

# 가짜 뉴스 사용할 파이프라인
def fake_news_pipeline(stt_text, sent_pipe):
    print("가짜 뉴스 시작")
    sent = sentiment(stt_text, sent_pipe)
    train_predict = text_preprocessing(stt_text)
    sent_predict = np.array(sent)
    pred = lstm_model.predict([sent_predict, train_predict])
    print("가짜 뉴스 끝끝")
    return pred
# https://www.youtube.com/watch?v=OkZX-QMV1-0
# uvicorn test:app --reload

@app.get('/analysis')
async def fake_news_detection(url: str):
    loop = asyncio.get_running_loop()
    start_time = time.time()

    # get_url 작업
    get_url_task = loop.run_in_executor(None, get_url, url)

    # # YouTube 다운로드 및 STT
    download_task = loop.run_in_executor(None, youtube_download, url)
    wav_path, title, vid = await download_task  # 결과를 받아옴
    stt_task = loop.run_in_executor(None, stt, wav_path)
    stt_result = await stt_task  # STT 결과를 받아옴
    
    fake_news_task = loop.run_in_executor(None, fake_news_pipeline, title + stt_result, sent_pipe)
    find_news_task = loop.run_in_executor(None, find_news_pipeline, stt_result, vid)
    audio_task = loop.run_in_executor(None, predict_audio, wav_path)
    
    # # 결과 수집 (await 사용)
    audio_result = await audio_task
    deepfake_result = await get_url_task
    fake_news_result = await fake_news_task  # 변경됨
    news_result = await find_news_task  # 변경됨
    
    # 응답 데이터 구성
    results = {
        'title': title,
        'content': news_result[1],
        'fakeNewsRate': round(1 - fake_news_result.item(), 2),  # 소수점 2자리로 반올림
        'news': news_result[0],
        'deepVoiceRate': round(audio_result[0], 2),  # 소수점 2자리로 반올림
        'deepFakeRate': round(deepfake_result, 2)  # 소수점 2자리로 반올림
    }
    print('실행 시간: ', time.time() - start_time)
    return results