# sigrecogtf.py

import cv2
import os
import tensorflow as tf
import numpy as np
import preprocessor

def run(mode='test', data_dir='data/test'):
    print('OpenCV version {} '.format(cv2.__version__))

    author = '021'
    training_folder = os.path.join(data_dir.replace('test', 'training'), author)
    test_folder = os.path.join(data_dir, author)

    training_data, training_labels = [], []
    for filename in os.listdir(training_folder):
        img = cv2.imread(os.path.join(training_folder, filename), 0)
        if img is not None:
            data = preprocessor.prepare(img)
            training_data.append(data)
            training_labels.append([0, 1] if "genuine" in filename else [1, 0])

    test_data, test_labels = [], []
    for filename in os.listdir(test_folder):
        img = cv2.imread(os.path.join(test_folder, filename), 0)
        if img is not None:
            data = preprocessor.prepare(img)
            test_data.append(data)
            test_labels.append([0, 1] if "genuine" in filename else [1, 0])

    sgd(training_data, training_labels, test_data, test_labels)

def regression(x):
    W = tf.Variable(tf.zeros([901, 2]), name="W")
    b = tf.Variable(tf.zeros([2]), name="b")
    return tf.matmul(x, W) + b

def sgd(train_x, train_y, test_x, test_y, learning_rate=0.01, epochs=10, batch_size=10):
    x = tf.placeholder(tf.float32, [None, 901])
    y = tf.placeholder(tf.float32, [None, 2])
    pred = regression(x)
    cost = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=pred, labels=y))
    optimizer = tf.train.GradientDescentOptimizer(learning_rate).minimize(cost)

    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        for epoch in range(epochs):
            for i in range(0, len(train_x), batch_size):
                end = i + batch_size
                batch_x = np.array(train_x[i:end])
                batch_y = np.array(train_y[i:end])
                sess.run(optimizer, feed_dict={x: batch_x, y: batch_y})

        correct = tf.equal(tf.argmax(pred, 1), tf.argmax(y, 1))
        accuracy = tf.reduce_mean(tf.cast(correct, tf.float32))
        print("Test Accuracy:", sess.run(accuracy, feed_dict={x: test_x, y: test_y}))
