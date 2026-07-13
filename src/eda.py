import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import os

def run():
    st.header("📊 Exploratory Data Analysis")
    st.subheader('Dataset Overview')
    
    # @st.cache_data
    def load_data(path):
        return pd.read_csv(path)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # st.write(base_dir)
    df = load_data(os.path.join(base_dir, "mineral_dataset.csv"))
    st.dataframe(df)
    
    st.subheader('Distribution Class')
    dis = df.groupby('label').agg(
        total = ('label','value_counts'),
    ).reset_index()
    st.dataframe(dis.sort_values('total', ascending=False))

    st.subheader('Visualization')
    fig, ax = plt.subplots(figsize=(14, 7))
    plt.pie(dis.total,labels=dis.label, autopct='%1.1f%%')
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("""
    **Insight:**  
    - **Malachite** merupakan kelas terbesar (**24.6%**) sehingga memiliki representasi data paling banyak.
    - **Bornite (17.9%)** dan **Chrysocolla (17.0%)** juga memiliki distribusi yang cukup tinggi.
    - **Biotite** merupakan kelas dengan proporsi terkecil (**7.2%**), diikuti **Muscovite (8.1%)** dan **Pyrite (10.3%)**.
    - Distribusi kelas **relatif seimbang** tanpa adanya ketimpangan yang ekstrem, sehingga cocok untuk proses klasifikasi.
    """)
