from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
import numpy as np
import torchaudio
import numpy as np
import torch.nn.functional as F

# 모델 불러오기
model_path = "./models"
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path)
model = Wav2Vec2ForSequenceClassification.from_pretrained(model_path)
model.eval()
torchaudio.set_audio_backend("PySoundFile")

# 오디오 파일 처리 함수
def preprocess_audio(file_path):
    audio, sr = torchaudio.load(file_path)
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
        audio = resampler(audio)
    audio = audio.squeeze().numpy()

    # 10초 고정 길이로 패딩 또는 자르기
    if len(audio) > 16000 * 10:
        audio = audio[:16000 * 10]
    else:
        audio = np.pad(audio, (0, 16000 * 10 - len(audio)), "constant")
    return audio

# 오디오 파일 예측 함수
def predict_audio(file_path):
    audio = preprocess_audio(file_path)
    input_values = feature_extractor(audio, return_tensors="pt").input_values
    logits = model(input_values).logits
    predicted_ids = np.argmax(logits[0].detach().numpy())
    # 소프트맥스 적용
    softmax_tensor = F.softmax(logits, dim=1)
    print(f"확률: {softmax_tensor[0][predicted_ids].item() * 100:.2f}%")
    # 1이면 fake 0이면 real
    print("예측 결과:", "fake" if predicted_ids == 1 else "real")
    
    
predict_audio("test/fake/female/fake_female_test_002.wav")