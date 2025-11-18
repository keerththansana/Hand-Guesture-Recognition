import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the model
model = load_model('model.keras')
print("Loaded model from disk")

# Define the class labels
class_labels = [chr(i) for i in range(ord('A'), ord('Z') + 1)]  # Generates classes ['A', 'B', ..., 'Z']

# Function to preprocess the image and classify it
def classify(img_array):
    img_array = img_array / 255.0  # Rescale
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    prediction = model.predict(img_array)
    class_index = np.argmax(prediction, axis=1)[0]
    class_label = class_labels[class_index]
    return class_label

# Initialize the webcam
cap = cv2.VideoCapture(0)

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Resize the image to match the input shape of the model
    resized = cv2.resize(gray, (256, 256))

    # Classify the gesture
    label = classify(resized)

    # Display the label on the frame
    cv2.putText(frame, label, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Display the resulting frame
    cv2.imshow('Hand Gesture Recognition', frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# When everything is done, release the capture and destroy all windows
cap.release()
cv2.destroyAllWindows()
