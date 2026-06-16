import streamlit as st
import pandas as pd
import numpy as np
import os
import requests
import tensorflow as tf
import gdown
import requests
import matplotlib.pyplot as plt
from keras.models import load_model

def run():
    st.title("Inference")
    
    @st.cache_resource
    def load_model():
        model_path = 'model_xception.h5'
        
        if not os.path.exists(model_path):
            with st.spinner("Downloading model..."):
                file_id = "1Z7TFvDdr6aPFYYRdsMQEBclQC5fyhe-O"
                url = f"https://drive.google.com/uc?id={file_id}"
                gdown.download(url, model_path, quiet=False)
        
        return load_model(model_path)

    model = load_model()
    
    def prediction(file, img_size=224):
        ## Load an image
        image_inf = tf.keras.utils.load_img(file, target_size=(img_size, img_size))

        ## Rescaling and reshaping image
        x = tf.keras.utils.img_to_array(image_inf)/255
        x = np.expand_dims(x, axis=0)
        image_infs = np.vstack([x])

        ## Predict
        y_pred_inf_proba = model.predict(image_infs, batch_size=10)
        y_pred_inf_cls = np.argmax(y_pred_inf_proba)
        class_names = ['biotite', 'bornite', 'chrysocolla', 'malachite', 'muscovite','pyrite', 'quartz']
        y_pred_class_name = class_names[np.argmax(y_pred_inf_proba[0])]

        return image_inf, y_pred_class_name
    
    ## Download the image
    url = "https://i.pinimg.com/736x/0e/e1/3e/0ee13eda69854f4b140357f2b5d6cbe7.jpg"

    response = requests.get(url)
    with open("inference-image.jpg", "wb") as f:
        f.write(response.content)

    ## Predict the image
    image_inf, y_pred_class_name = prediction('inference-image.jpg')

    ## Show the prediction
    plt.imshow(image_inf)
    print('Prediction : ', y_pred_class_name)