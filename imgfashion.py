import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Load the Fashion MNIST dataset
fashion_mnist = tf.keras.datasets.fashion_mnist #using the Fashion MNIST dataset, which has 70,000 grayscale images of clothes.
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data() 
# train_images and train_labels: used to teach the model.
# test_images and test_labels: used to check how well the model learned.

# Normalize pixel values
train_images = train_images / 255.0 # Pixel values range from 0 to 255. Dividing by 255 makes them range from 0 to 1.
test_images = test_images / 255.0

# Define class names
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Build the model
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
model.fit(train_images, train_labels, epochs=10)

# Evaluate the model
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f"Test accuracy: {test_acc:.2f}")

# Predict and visualize
predictions = model.predict(test_images)

plt.figure(figsize=(6,3))
plt.imshow(test_images[0], cmap=plt.cm.binary)
plt.title(f"Prediction: {class_names[predictions[0].argmax()]}")
plt.show()
