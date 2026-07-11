import yt_dlp
from pydub import AudioSegment
import speech_recognition as sr
import google.generativeai as genai
from googlesearch import search
import base64

# 1. 유튜브 영상에서 오디오 추출하기
def download_audio_from_youtube(youtube_url, output_path="audio.mp3"):
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': 'audio.%(ext)s',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([youtube_url])
    return output_path

# 2. mp3 파일을 WAV 파일로 변환하기
def convert_mp3_to_wav(mp3_file, wav_file="audio.wav"):
    audio = AudioSegment.from_mp3(mp3_file)
    audio.export(wav_file, format="wav")
    return wav_file

# 3. 오디오를 텍스트로 변환하기
def convert_audio_to_text(audio_file):
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_file) as source:
        audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data, language="ko-KR")
    return text

# 4. 텍스트 파일로 저장하기
def save_text_to_file(text, output_path="output.txt"):
    with open(output_path, "w", encoding="utf-8") as file:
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

# 7. 전체 프로세스 실행하기
def main(youtube_url, api_key_file_path):
    print("1. 유튜브 오디오 다운로드 중...")
    mp3_file = download_audio_from_youtube(youtube_url)

    print("2. MP3를 WAV로 변환 중...")
    wav_file = convert_mp3_to_wav(mp3_file)

    print("3. 오디오를 텍스트로 변환 중...")
    text = convert_audio_to_text(wav_file)
    save_text_to_file(text)

    print("4. 텍스트 요약 중...")
    summary_text = summarize_text_with_genai(api_key_file_path, "output.txt")
    print(f"요약 텍스트: {summary_text}")

    print("5. 구글 뉴스 검색 중...")
    news_links = search_google_news(summary_text)
    
    related = {}
    print("구글 뉴스 검색 결과:")
    for i, link in enumerate(news_links, start=1):
        related[i] = link
    
    return related
