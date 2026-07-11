import asyncio
from fastapi import FastAPI
import re
import yt_dlp
from transformers import pipeline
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

# 모델 불러오고 시작
# word2vec bin 파일 경로
model_path = 'GoogleNews-vectors-negative300.bin'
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
lstm_model = load_model('best_model.keras')

app = FastAPI()

# -----------------------------------------------------------------------------------
# 1. 유튜브 음원 추출
def youtube_download(url):
  match = re.search(r"v=([a-zA-Z0-9_-]+)", url)
  if match:
    video_id = match.group(1)
    url = "https://www.youtube.com/watch?v="+video_id
    ydl_opts = {
        'format': 'bestaudio/best',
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
# 2. stt --------------- 시간 오래 걸릴시 whisper 모델 tiny로 변경경
def stt(wav_file_path):
    pipe = pipeline("automatic-speech-recognition", model="openai/whisper-base")
    pred = pipe(wav_file_path, return_timestamps=True)
    return pred['text']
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
    prompt = "Summarize this document in one sentence"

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
    # 알파벳, 숫자, 한글, 공백만 남기고 나머지 문자 제거
    regex = r'[^0-9가-힣.\s]'  # 영어, 숫자, 한글, 마침표, 공백만 남기기
    processed_text = re.sub(regex, '', text)
    return processed_text

# 형태소 분석 후 불용어 제거 함수
def remove_stopwords(text):
    morphs = okt.nouns(text)  # 형태소 단위로 분리
    filtered_morphs = [word for word in morphs if word not in stopwords]  # 불용어를 제외한 단어들만 필터링
    return filtered_morphs

def sentiment(text, sent_pipe):
    # KSS로 문장 토큰화
    sentences = kss.split_sentences(text)
    # print("토큰화된 문장들:")
    # print(sentences)

    emotion = sent_pipe(sentences)
    # print(emotion)

    # label을 0, 1, 2로 변환
    label_mapping = {'negative': 1, 'neutral': 2, 'positive': 3}

    # 변환된 데이터
    converted_data = [label_mapping[item['label']] for item in emotion]

    # 결과 출력
    # print(converted_data)

    # 극성 값들을 패딩으로 맞추기
    padded_polarities = pad_sequences([converted_data], padding='pre', maxlen=10)
    print(padded_polarities)
    return padded_polarities


# 각 단어에 대한 벡터를 얻기 위한 함수
def get_word2vec_vector(word):
    try:
        return word2vec_model[word]
    except KeyError:
        return np.zeros(word2vec_model.vector_size)  # 단어가 없으면 0 벡터 반환

# `nouns` 데이터를 벡터화 (각 단어를 Word2Vec 벡터로 변환 후 평균을 취함)
def vectorize_nouns(nouns):
    # 단어 벡터 리스트 생성
    word_vectors = [get_word2vec_vector(word) for word in nouns]

    # 빈 리스트 처리 (만약 명사가 없다면 0 벡터 반환)
    if len(word_vectors) == 0:
        return np.zeros(word2vec_model.vector_size)  # 빈 리스트는 300차원 벡터로 처리

    # 단어 벡터의 평균을 구함
    return np.mean(word_vectors, axis=0)  # 300차원 벡터로 반환

def text_preprocessing(text):
    pre_text = preprocess_text(text)
    nouns_text = remove_stopwords(pre_text)
    vectorize_nouns_predict = vectorize_nouns(nouns_text)
    return pad_sequences([vectorize_nouns_predict], maxlen=300, padding='pre', dtype='float32')

# 관련 뉴스 사용할 파이프라인인 
def find_news_pipeline(stt_text, video_id):
    save_text_to_file(stt_text, video_id+'.txt')
    summary_text = summarize_text_with_genai('api_key.txt', "./text/"+video_id+'.txt', './summary/'+video_id+'.txt')
    news_links = search_google_news(summary_text)
    for i, link in enumerate(news_links, start=1):
        print(f"{i}. {link}")
    return news_links

# 가짜 뉴스 사용할 파이프라인
def fake_news_pipeline(stt_text, sent_pipe):
    sent = sentiment(stt_text, sent_pipe)
    train_predict = text_preprocessing(stt_text)
    sent_predict = np.array(sent)
    pred = lstm_model.predict([sent_predict, train_predict])
    return pred

app = FastAPI()

@app.get('/fake-news')
async def fake_news_detection(url: str):
    wav_file_path, title, video_id = youtube_download(url)
    stt_text = stt(wav_file_path)
    async with asyncio.TaskGroup() as tg:
        fake_news_rate = tg.create_task(fake_news_pipeline(stt_text, sent_pipe))
        url_list = tg.create_task(find_news_pipeline(stt_text, video_id))
    return {
        'fake_news_detection': 1 - fake_news_rate.item(),
        'url_list': url_list
        }
