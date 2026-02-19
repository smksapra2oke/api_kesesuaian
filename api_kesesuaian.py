import pickle
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Load model dan encoder
model = pickle.load(open("model_kesesuaian.pkl", "rb"))
encoder_jurusan = pickle.load(open("encoder_jurusan.pkl", "rb"))
encoder_bidang = pickle.load(open("encoder_bidang_pekerjaan.pkl", "rb"))
encoder_jabatan = pickle.load(open("encoder_jabatan_pekerjaan.pkl", "rb"))
feature_list = pickle.load(open("feature_list.pkl", "rb"))

class InputData(BaseModel):
    jurusan: str
    bidang_pekerjaan: str
    jabatan_pekerjaan: str
    tahun_lulus: int

@app.post("/predict")
def predict(data: InputData):

    try:
        jurusan = encoder_jurusan.transform([data.jurusan])[0]
        bidang = encoder_bidang.transform([data.bidang_pekerjaan])[0]
        jabatan = encoder_jabatan.transform([data.jabatan_pekerjaan])[0]
    except:
        return {"error": "Kategori tidak dikenal model"}

    input_df = pd.DataFrame([[
        jurusan,
        bidang,
        jabatan,
        data.tahun_lulus
    ]], columns=feature_list)

    probability = model.predict_proba(input_df)[0][1]
    persen = round(probability * 100, 2)

    if persen >= 85:
        label = "Sangat Sesuai"
    elif persen >= 70:
        label = "Cukup Sesuai"
    else:
        label = "Kurang Sesuai"

    return {
        "persentase": persen,
        "label": label
    }
