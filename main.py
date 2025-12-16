from fastapi import FastAPI, UploadFile, File, HTTPException
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torchaudio import transforms
import io
import soundfile as sf

gtzan_app = FastAPI(title="GTZAN Audio Classification API")

class CheckAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.first(x)
        return self.second(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = nn.Sequential(
    transforms.MelSpectrogram(sample_rate=22050, n_mels=64),
    transforms.AmplitudeToDB()
)

max_len = 100

genres = torch.load("genre_music_gtzan.pth")
index_to_label = {i: g for i, g in enumerate(genres)}

model = CheckAudio().to(device)
model.load_state_dict(torch.load("model_music_gtzan.pth", map_location=device))
model.eval()


def change_audio(waveform, sr):
    if waveform.ndim > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != 22050:
        waveform = transforms.Resample(sr, 22050)(waveform)

    spec = transform(waveform).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]
    else:
        spec = F.pad(spec, (0, max_len - spec.shape[1]))

    return spec



@gtzan_app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are supported")

    try:
        data = await file.read()
        waveform, sr = sf.read(io.BytesIO(data), dtype="float32")
        waveform = torch.tensor(waveform)

        spec = change_audio(waveform, sr).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(spec)
            pred_idx = torch.argmax(output, dim=1).item()
            pred_label = index_to_label[pred_idx]

        return {
            "filename": file.filename,
            "predicted_index": pred_idx,
            "predicted_genre": pred_label
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))