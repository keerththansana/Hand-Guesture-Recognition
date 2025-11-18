from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Dense, Flatten
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Building the CNN model
model = Sequential()
model.add(Conv2D(32, (3, 3), input_shape=(256, 256, 1), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(256, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dense(units=150, activation='relu'))
model.add(Dropout(0.25))

model.add(Dense(units=26, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Data augmentation for training and validation sets
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=12.,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.15,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

# Training set
training_set = train_datagen.flow_from_directory(
    'HandGestureDataset/train',
    target_size=(256, 256),
    color_mode='grayscale',
    batch_size=8,
    classes=[chr(i) for i in range(ord('A'), ord('Z') + 1)],  # Generates classes ['A', 'B', ..., 'Z']
    class_mode='categorical'
)

# Validation set
val_set = val_datagen.flow_from_directory(
    'HandGestureDataset/test',
    target_size=(256, 256),
    color_mode='grayscale',
    batch_size=8,
    classes=[chr(i) for i in range(ord('A'), ord('Z') + 1)],
    class_mode='categorical'
)

# Callbacks
callback_list = [
    EarlyStopping(monitor='val_loss', patience=10),
    ModelCheckpoint(filepath="model.keras", monitor='val_loss', save_best_only=True, verbose=1)
]

# Model training
model.fit(
    training_set,
    steps_per_epoch=len(training_set),
    epochs=5,
    validation_data=val_set,
    validation_steps=len(val_set),
    callbacks=callback_list
)

# Optional: Save model architecture and weights
model_json = model.to_json()
with open("model.json", "w") as json_file:
    json_file.write(model_json)

model.save_weights("model.h5")
print("Saved model to disk")
