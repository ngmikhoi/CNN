import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import matplotlib.pyplot as plt


cifar10 = keras.datasets.cifar10

(x_train, y_train), (x_test, y_test) = cifar10.load_data()


x_train, x_test = x_train.astype('float32') / 255.0, x_test.astype('float32') / 255.0

class_names = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

def show():
    plt.figure(figsize=(10,10))
    for i in range(25):
        plt.subplot(5,5,i+1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.imshow(x_train[i], cmap=plt.cm.binary)
        plt.xlabel(class_names[y_train[i][0]])
    plt.show()
    
# show()


model = keras.models.Sequential()

model.add(layers.Conv2D(32, (3,3), strides=(1,1), padding='same', kernel_initializer='he_uniform', activation='relu', input_shape=(32,32,3)))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(32, 3, padding='same', kernel_initializer='he_uniform', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Dropout(0.2))

model.add(layers.Conv2D(64, 3, padding='same', kernel_initializer='he_uniform', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(64, 3, padding='same', kernel_initializer='he_uniform', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Dropout(0.3))

model.add(layers.Conv2D(128, 3, padding='same', kernel_initializer='he_uniform', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(128, 3, padding='same', kernel_initializer='he_uniform', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Dropout(0.4))


model.add(layers.Flatten())
model.add(layers.Dense(128, kernel_initializer='he_uniform', activation='relu'))
model.add(layers.BatchNormalization())
model.add(layers.Dropout(0.5))

model.add(layers.Dense(10))

loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
optimizer = keras.optimizers.Adam(learning_rate=0.001)
metrics = ["accuracy"]

model.compile(optimizer=optimizer, loss=loss, metrics=metrics)

batch_size = 64
epochs = 50
earlystopping = keras.callbacks.EarlyStopping(monitor='val_loss', mode='min', patience=5, restore_best_weights=True)

datagen = keras.preprocessing.image.ImageDataGenerator(width_shift_range=0.1, height_shift_range=0.1, horizontal_flip=True,rotation_range=20)
it_train = datagen.flow(x_train, y_train, batch_size=batch_size)

history = model.fit(it_train, epochs=epochs, verbose=2, validation_data=(x_test, y_test), callbacks=[earlystopping])

model.evaluate(x_test, y_test, batch_size=batch_size, verbose=2)

model.save('cnn_model.keras')

history_df = pd.DataFrame(history.history)
history_df.loc[:, ['loss', 'val_loss']].plot()
history_df.loc[:, ['accuracy', 'val_accuracy']].plot()
plt.show()

new_model = keras.models.load_model('cnn_model.keras')
new_model.summary()
new_model.evaluate(x_test, y_test, batch_size=64, verbose=2)

    