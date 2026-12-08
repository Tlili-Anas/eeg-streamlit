import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import io

# 1. Définition du modèle (doit être identique à l'entraînement)
class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o, k, s=1):
            return nn.Sequential(nn.Conv1d(i, o, k, stride=s, padding=k//2),
                                 nn.BatchNorm1d(o), nn.ELU())
        self.net = nn.Sequential(
            blk(1, 16, 63, 4), nn.MaxPool1d(4),
            blk(16, 32, 15),  nn.MaxPool1d(4),
            blk(32, 64, 7),   nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), nn.Dropout(0.5), nn.Linear(64, 2))
    def forward(self, x): return self.net(x)

# 2. Configuration de la page
st.set_page_config(page_title="Classifieur EEG", page_icon="🧠")
st.title("🧠 Classifieur d'états EEG")
st.write("Chargez un fichier Excel (.xlsx) d'un essai EEG pour savoir si la personne est en **Concentration** ou en **Repos calme**.")

# 3. Chargement du modèle
@st.cache_resource
def load_model():
    model = CNN1D()
    model.load_state_dict(torch.load('cnn1d_final.pt', map_location='cpu'))
    model.eval()
    p = np.load('preproc_cnn1d.npz')
    return model, float(p['mu']), float(p['sd']), int(p['N'])

try:
    model, MU, SD, N = load_model()
except Exception as e:
    st.error(f"Erreur de chargement du modèle : {e}")
    st.stop()

# 4. Upload du fichier
uploaded_file = st.file_uploader("Choisissez un fichier .xlsx", type=["xlsx"])

if uploaded_file is not None:
    try:
        df = pd.read_excel(io.BytesIO(uploaded_file.read()), sheet_name='EEG_Brut')
        if 'Indice' in df.columns: 
            df = df.sort_values('Indice')
        
        sig = df['EEG_Brut'].values.astype(np.float32)
        if len(sig) >= N: 
            sig = sig[:N]
        else: 
            sig = np.concatenate([sig, np.full(N-len(sig), sig.mean(), dtype=np.float32)])
            
        x = np.clip((sig - MU) / SD, -5, 5)
        xt = torch.tensor(x[None, None, :], dtype=torch.float32)
        
        with torch.no_grad():
            prob = torch.softmax(model(xt), dim=1)[0, 1].item()
            
        st.divider()
        if prob > 0.5:
            st.success(f"### État détecté : **Concentration**")
            st.progress(prob, text=f"Probabilité de concentration : {prob*100:.1f}%")
        else:
            st.info(f"### État détecté : **Repos calme**")
            st.progress(1-prob, text=f"Probabilité de repos : {(1-prob)*100:.1f}%")
            
    except Exception as e:
        st.error(f"Erreur lors de la lecture du fichier : {e}")