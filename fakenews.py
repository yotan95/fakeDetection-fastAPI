from multiprocessing import process
import re
from konlpy.tag import Okt
import kss
from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import pipeline
from tensorflow.keras.models import load_model
import gensim
import yt_dlp
import torch

# 형태소 분석기 초기화
okt = Okt()

# 불용어 사전 (주로 조사와 같은 불필요한 단어들)
stopwords = [
    '이', '가', '은', '는', '을', '를', '에', '와', '과', '으로', '도', '들', '하다', '에', '의', '있다', '없다',
    '한', '그', '수', '그것', '따라', '그러나', '그런', '말', '시작', '같다', '왜', '무엇', '어떻게', '여기', '이것',
    '저것', '또', '그러', '저', '그녀', '그가', '그러므로', '때문', '기타', '자신', '우리는', '저희', '이러한', '어떤',
    '그것', '싶다', '하려면', '하는', '않다', '것', '던'
]

def youtube_download(url):
  # YouTube에서 음악 다운로드
  match = re.search(r"v=([a-zA-Z0-9_-]+)", url)
  if match:
    video_id = match.group(1)
    url = "https://www.youtube.com/watch?v="+video_id  # YouTube 링크
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': video_id+'.%(ext)s',  # 파일 이름에 동영상 제목 포함
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
    }
    res = ''
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        # ydl.download([url])
        info_dict = ydl.extract_info(url, download=True)
        video_title = info_dict.get('title', None)  # 동영상 제목 추출
    pipe = pipeline("automatic-speech-recognition", model="openai/whisper-base")
    pred = pipe(video_id+'.wav', return_timestamps=True)
    return video_title + pred['text']
  else:
      print("No video ID found.")
      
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

def sentiment(text):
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

# word2vec bin 파일 경로
model_path = '/content/drive/MyDrive/ColabNotebooks/big_project/GoogleNews-vectors-negative300 (1).bin'

# bin 파일을 로드
word2vec_model = gensim.models.KeyedVectors.load_word2vec_format(model_path, binary=True)

#입력란
text = youtube_download('https://www.youtube.com/watch?v=B7drPc94njU')
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
sent_pipe = pipeline("text-classification", model="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual")
sent = sentiment(text)
pre_text = preprocess_text(text)
nouns_text = remove_stopwords(pre_text)
vectorize_nouns_predict = vectorize_nouns(nouns_text)
train_predict = pad_sequences([vectorize_nouns_predict], maxlen=300, padding='pre', dtype='float32')
sent_predict = np.array(sent)
model = load_model('/content/drive/MyDrive/ColabNotebooks/big_project/lstm_model.keras')
model.predict([sent_predict, train_predict])