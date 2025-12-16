from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio import transforms
import torchaudio
import io
import soundfile as sf
import streamlit as st

gtzan_app = FastAPI()

class CheckAudio(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
      nn.Conv2d(1,16, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.Conv2d(16,32, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.MaxPool2d(2),
      nn.AdaptiveAvgPool2d((8,8))
    )
    self.second = nn.Sequential(
      nn.Flatten(),
      nn.Linear(32*8*8, 128),
      nn.ReLU(),
      nn.Linear(128,10)
    )
  def forward(self, x):
    x = x.unsqueeze(1)
    x = self.first(x)
    x = self.second(x)
    return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = nn.Sequential(
    transforms.MelSpectrogram(sample_rate=22050, n_mels=64),
    transforms.AmplitudeToDB()
)
max_len = 100

genres = torch.load('genre_music_gtzan.pth')
index_to_label = {ind: lab for ind, lab in enumerate(genres)}
model = CheckAudio()
model.load_state_dict(torch.load('model_music_gtzan.pth', map_location=device))
model.to(device)
model.eval()

def change_audio(waveform, sr):
    if sr != 22050:
        resample = transforms.Resample(orig_freq=sr, new_freq=22050)
        waveform = resample(waveform)

    spec = transform(waveform).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]

    if spec.shape[1] < max_len:
        count_len = max_len - spec.shape[1]
        spec = F.pad(spec, (0, count_len))

    return spec

st.title('GTZAN Model')
st.text('Загрузите аудиофайл')
audio_file = st.file_uploader('Выберите файл', type=['wav'])

if not audio_file:
    st.warning('Загрузите .wav файл')
else:
    st.audio(audio_file)
if st.button('Распазнать'):
    try:
        data = audio_file.read()
        wf, sr = sf.read(io.BytesIO(data), dtype='float32')
        wf = torch.tensor(wf).T
        spec = change_audio(wf, sr).unsqueeze(0).to(device)
        with torch.no_grad():
            y_pred = model(spec)
            pred_ind = torch.argmax(y_pred, dim=1).item()
            pred_class = index_to_label[pred_ind]

        st.success(f'Index: {pred_ind}, Genre: {pred_class}')

    except Exception as e:
        st.exception(HTTPException(status_code=500, detail=str(e)))

