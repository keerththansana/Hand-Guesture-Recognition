from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import model_from_json   


import numpy as np
import os

# Load the model
json_file = open('model.json', 'r')
loaded_model_json = json_file.read()
json_file.close()
model = model_from_json(loaded_model_json)
model.load_weights("model.h5")   


print("Loaded model from disk")


def classify(img_file):
    img_name = img_file
    test_image = load_img(img_name, target_size=(256,   
 256), color_mode='grayscale')

    test_image = img_to_array(test_image) / 255.0  # Normalize
    test_image = np.expand_dims(test_image, axis=0)

    result = model.predict(test_image)
    max_prob_index = np.argmax(result[0])

    classes = [chr(i) for i in range(ord('A'), ord('Z') + 1)]  # Generates classes ['A', 'B', ..., 'Z']
    predicted_class = classes[max_prob_index]

    print(f"Image Name: {img_name}, Predicted Result: {predicted_class}")


path = 'C:/Users/Keerththansana/Desktop/Project2/Check1'
files = [os.path.join(r, file) for r, d, f in os.walk(path) for file in f if file.endswith('.png')]

for f in files:
    classify(f)
    print('\n')