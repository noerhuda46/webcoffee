import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Judul Aplikasi
st.title("Coffee Clustering Analysis")
st.subheader("Segmentasi Kualitas Kopi Berdasarkan Karakteristik Sensorik")

st.write("""
Aplikasi ini menggunakan model clustering untuk mengelompokkan kopi berdasarkan karakteristik sensoriknya.
Masukkan nilai-nilai berikut untuk mengetahui cluster mana yang paling sesuai dengan profil kualitas kopi Anda.
""")

# Muat Model
@st.cache_resource
def load_model():
    with open('coffee_clustering_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    return model_data

try:
    model_data = load_model()
    model = model_data['model']
    scaler = model_data['scaler']
    imputer = model_data['imputer']
    numeric_features = model_data['numeric_features']
    st.success("Model berhasil dimuat!")
except FileNotFoundError:
    st.error("File coffee_clustering_model.pkl tidak ditememukan. Pastikan model telah disimpan terlebih dahulu.")
    st.stop()

# Input Pengguna
st.sidebar.header("Input Karakteristik Kopi")

# Definisikan fitur-fitur numerik yang digunakan untuk clustering
aroma = st.sidebar.slider("Aroma (1-10)", min_value=5.0, max_value=9.0, value=7.5, step=0.05)
flavor = st.sidebar.slider("Flavor (1-10)", min_value=5.0, max_value=9.0, value=7.5, step=0.05)
aftertaste = st.sidebar.slider("Aftertaste (1-10)", min_value=5.0, max_value=9.0, value=7.5, step=0.05)
acidity = st.sidebar.slider("Acidity (1-10)", min_value=5.0, max_value=9.0, value=7.5, step=0.05)
body = st.sidebar.slider("Body (1-10)", min_value=5.0, max_value=9.0, value=7.5, step=0.05)
balance = st.sidebar.slider("Balance (1-10)", min_value=5.0, max_value=9.0, value=7.5, step=0.05)
uniformity = st.sidebar.slider("Uniformity (0-10)", min_value=0.0, max_value=10.0, value=10.0, step=0.1)
clean_cup = st.sidebar.slider("Clean Cup (0-10)", min_value=0.0, max_value=10.0, value=10.0, step=0.1)
sweetness = st.sidebar.slider("Sweetness (0-10)", min_value=0.0, max_value=10.0, value=10.0, step=0.1)
overall = st.sidebar.slider("Overall (1-10)", min_value=5.0, max_value=10.0, value=7.5, step=0.05)
total_cup_points = st.sidebar.slider("Total Cup Points", min_value=70.0, max_value=95.0, value=83.0, step=0.1)
moisture_percentage = st.sidebar.slider("Moisture Percentage (%)", min_value=0.05, max_value=0.15, value=0.11, step=0.005)

# Tombol Prediksi
if st.sidebar.button("Analisis Cluster"):
    # Buat dataframe dari input pengguna
    input_data = pd.DataFrame({
        'Aroma': [aroma],
        'Flavor': [flavor],
        'Aftertaste': [aftertaste],
        'Acidity': [acidity],
        'Body': [body],
        'Balance': [balance],
        'Uniformity': [uniformity],
        'Clean Cup': [clean_cup],
        'Sweetness': [sweetness],
        'Overall': [overall],
        'Total Cup Points': [total_cup_points],
        'Moisture Percentage': [moisture_percentage]
    })
    
    # Lakukan imputasi
    input_imputed = pd.DataFrame(imputer.transform(input_data), columns=input_data.columns)
    
    # Lakukan scaling
    input_scaled = pd.DataFrame(scaler.transform(input_imputed), columns=input_imputed.columns)
    
    # Lakukan prediksi cluster
    cluster_prediction = model.predict(input_scaled)[0]
    
    # Tampilkan hasil
    st.header("Hasil Analisis Cluster")
    
    # Tampilkan informasi cluster
    cluster_info = {
        0: "Cluster 0 - Kopi dengan kualitas menengah (Medium Quality)",
        1: "Cluster 1 - Kopi dengan kualitas tinggi (High Quality)",
        2: "Cluster 2 - Kopi dengan karakteristik khusus (Special Characteristic)",
        3: "Cluster 3 - Kopi dengan kualitas premium (Premium Quality)"
    }
    
    st.success(f"Kopi ini termasuk dalam: **{cluster_info[cluster_prediction]}**")
    
    # Tampilkan detail input
    st.subheader("Detail Karakteristik Kopi")
    input_df = pd.DataFrame({
        'Fitur': ['Aroma', 'Flavor', 'Aftertaste', 'Acidity', 'Body', 'Balance', 'Uniformity', 'Clean Cup', 'Sweetness', 'Overall', 'Total Cup Points', 'Moisture Percentage'],
        'Nilai': [aroma, flavor, aftertaste, acidity, body, balance, uniformity, clean_cup, sweetness, overall, total_cup_points, moisture_percentage]
    })
    st.dataframe(input_df)
    
    # Tampilkan visualisasi
    st.subheader("Visualisasi Profil Sensorik Kopi")
    st.bar_chart(input_df.set_index('Fitur'))

# Tampilkan informasi tentang model
st.sidebar.subheader("Tentang Model")
st.sidebar.info("""
Model ini menggunakan algoritma K-Means Clustering untuk mengelompokkan kopi berdasarkan 
karakteristik sensoriknya. Model telah dilatih menggunakan dataset kualitas kopi 
dengan berbagai parameter sensorik seperti aroma, rasa, aftertaste, keasaman, body, 
dan parameter lainnya.
""")

# Tambahkan informasi tentang clustering
st.subheader("Tentang Clustering Kopi")
st.write("""
Clustering kualitas kopi membantu produsen dan penjual kopi dalam:
- **Segmentasi Pasar**: Mengelompokkan kopi berdasarkan profil sensorik untuk strategi pemasaran
- **Penetapan Harga**: Menentukan harga berdasarkan kualitas dan karakteristik
- **Pengembangan Produk**: Membantu dalam pengembangan produk baru berdasarkan preferensi konsumen
""")

# Tampilkan beberapa contoh hasil clustering dari data asli
st.subheader("Contoh Hasil Clustering")
st.write("""
Dari analisis sebelumnya, kami menemukan 4 cluster utama kopi berdasarkan kualitas dan karakteristik sensoriknya:
- **Cluster 0**: Kopi dengan kualitas menengah, biasanya memiliki skor sensorik yang seimbang
- **Cluster 1**: Kopi dengan kualitas tinggi, memiliki skor sensorik yang unggul
- **Cluster 2**: Kopi dengan karakteristik khusus, mungkin memiliki keunikan tertentu
- **Cluster 3**: Kopi dengan kualitas premium, biasanya memiliki skor tertinggi di berbagai aspek
""")