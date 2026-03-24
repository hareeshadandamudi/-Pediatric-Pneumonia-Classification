import numpy as np
from keras.layers import Dense
from keras.layers import Dropout
from keras.layers import Flatten
from keras.layers import Conv1D
from keras.layers import MaxPooling1D
from keras.models import Sequential

from Evaluation import Evaluation


def Model_DCNN(trainX, trainy, testX, testy, Optimizer=None):
    if Optimizer is None:
        Optimizer = 'adam'
    dropout = 0.5
    hN = 100
    IMG_SIZE = 256
    Train_X = np.zeros((trainX.shape[0], IMG_SIZE, IMG_SIZE))
    for i in range(trainX.shape[0]):
        temp = np.resize(trainX[i], (IMG_SIZE * IMG_SIZE))
        Train_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE))

    Test_X = np.zeros((testX.shape[0], IMG_SIZE, IMG_SIZE))
    for i in range(testX.shape[0]):
        temp = np.resize(testX[i], (IMG_SIZE * IMG_SIZE))
        Test_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE))

    model = Sequential()
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(256, 256)))
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
    model.add(Dropout(dropout))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(hN, activation='relu'))
    model.add(Dense(trainy.shape[1], activation='softmax'))
    model.compile(loss='binary_crossentropy', optimizer=Optimizer, metrics=['accuracy'], run_eagerly=True)
    # fit network
    model.fit(Train_X, trainy, epochs=1, batch_size=4, validation_data=(Test_X, testy))

    pred = model.predict(Test_X)
    avg = (np.min(pred) + np.max(pred)) / 2
    pred[pred >= avg] = 1
    pred[pred < avg] = 0
    Eval = Evaluation(testy, pred)
    return Eval, pred


