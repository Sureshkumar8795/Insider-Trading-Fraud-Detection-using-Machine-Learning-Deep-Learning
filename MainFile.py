
#============================= IMPORT LIBRARIES =============================

import pandas as pd
from sklearn import preprocessing
from tkinter.filedialog import askopenfilename


#============================= DATA SELECTION ==============================

filename = askopenfilename()
dataframe=pd.read_csv(filename)
print("========================= Input Data ============================")
print()
print(dataframe.head(20))

#============================= PREPROCESSING ==============================

#==== checking missing values ====

print("==================== Checking Missing Values ===================")
print()
print(dataframe.isnull().sum())


#==== label encoding ====

print("==================== Before Label Encoding   ===================")
print()
print(dataframe['Transaction Date'].head(15))
print(dataframe['Buy/Sell'].head(15))
print(dataframe['Acceptance Date Time'].head(15))
print(dataframe['Issuer Name'].head(15))
print(dataframe['Issuer Trading Symbol'].head(15))
print(dataframe['Reporting Owner Name'].head(15))
print(dataframe['Form'].head(15))
print(dataframe['sector'].head(15))
print(dataframe['market_cap'].head(15))





print()
label_encoder=preprocessing.LabelEncoder()

print("==================== After Label Encoding   ===================")
print()
dataframe['Transaction Date']=label_encoder.fit_transform(dataframe['Transaction Date'])
dataframe['Buy/Sell']=label_encoder.fit_transform(dataframe['Buy/Sell'])
dataframe['Acceptance Date Time']=label_encoder.fit_transform(dataframe['Acceptance Date Time'])
dataframe['Issuer Name']=label_encoder.fit_transform(dataframe['Issuer Name'])
dataframe['Reporting Owner Relationship']=label_encoder.fit_transform(dataframe['Reporting Owner Relationship'])


dataframe['Issuer Trading Symbol']=label_encoder.fit_transform(dataframe['Issuer Trading Symbol'])
dataframe['Reporting Owner Name']=label_encoder.fit_transform(dataframe['Reporting Owner Name'])
dataframe['Form']=label_encoder.fit_transform(dataframe['Form'])
dataframe['sector']=label_encoder.fit_transform(dataframe['sector'])
dataframe['market_cap']=label_encoder.fit_transform(dataframe['market_cap'])

dataframe['Transcation Share']=label_encoder.fit_transform(dataframe['Transcation Share'])
dataframe['Price Per share']=label_encoder.fit_transform(dataframe['Price Per share'])
dataframe['Total Value']=label_encoder.fit_transform(dataframe['Total Value'])
dataframe['Shares Owned Following Transaction']=label_encoder.fit_transform(dataframe['Shares Owned Following Transaction'])



print(dataframe.head(20))

#============================= PCA ==============================


X = dataframe.drop(["Unnamed: 0"],axis=1)
Y = dataframe["Label"]


from sklearn.decomposition import PCA

pca = PCA(n_components = 2)
 
X_train = pca.fit_transform(X)


print("---------------------------------------------------")
print("====== Principle component Analysis ==============")
print("---------------------------------------------------")
print()
print(" The original features is :", X.shape[1])
print()
print(" The reduced feature is :",X_train.shape[1 ] )
print()

#======================== DATA SPLITTING ================================

from matplotlib import pyplot as plt 
from sklearn import metrics

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=1)

#=========================== AUTO ENCODER ============================

from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import  Input,Dense
from tensorflow.keras import regularizers

# ==== INPUT LAYER ====
input_layer = Input(shape =(X.shape[1], ))
  
# ===== ENCODE THE DATA ====
encoded = Dense(100, activation ='tanh',activity_regularizer = regularizers.l1(10e-5))(input_layer)
encoded = Dense(50, activation ='tanh',activity_regularizer = regularizers.l1(10e-5))(encoded)
encoded = Dense(25, activation ='tanh',activity_regularizer = regularizers.l1(10e-5))(encoded)
encoded = Dense(12, activation ='tanh',activity_regularizer = regularizers.l1(10e-5))(encoded)
encoded = Dense(6, activation ='relu')(encoded)
  
# ===== DECODE THE DATA =====
decoded = Dense(12, activation ='tanh')(encoded)
decoded = Dense(25, activation ='tanh')(decoded)
decoded = Dense(50, activation ='tanh')(decoded)
decoded = Dense(100, activation ='tanh')(decoded)
  
# ==== OUTPUT LAYER ====
output_layer = Dense(X.shape[1], activation ='relu')(decoded)

autoencoder = Model(input_layer, output_layer)
autoencoder.compile(optimizer ="adadelta", loss ="mse")

import numpy as np


#======================== CLASSIFICATION ==============================

#==== RANDOM FOREST ====


# from sklearn.ensemble import RandomForestClassifier

# regressor = RandomForestClassifier(n_estimators = 10) 
 
# # fit the regressor with x and y data
# regressor.fit(x_train, y_train) 

# Y_pred = regressor.predict(x_test)

# Accuracy_lr=metrics.accuracy_score(y_test,Y_pred)*100

# from sklearn.metrics import confusion_matrix
# cm1=confusion_matrix(y_test, Y_pred)

# TP = cm1[0][0]
# FP = cm1[0][1]
# FN = cm1[1][0]
# TN = cm1[1][1]

# #Total TP,TN,FP,FN
# Total=TP+FP+FN+TN

# #Accuracy Calculation
# DT=((TP+TN)/Total)*100
# print()
# print("2.Random forest",DT,'%')
# print()





# ======================================================


import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# Generate synthetic data
data = X.values

# Visualize the data
plt.scatter(data[:, 0], data[:, 1], s=50)
plt.title("Generated Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# Apply K-means clustering
kmeans = KMeans(n_clusters=2, random_state=0)
kmeans.fit(data)
Class_kmean = kmeans.predict(data)
# Get cluster centers and labels
centers = kmeans.cluster_centers_
labels = kmeans.labels_

# Visualize the clustering results
plt.scatter(data[:, 0], data[:, 1], c=labels, s=50, cmap='viridis')
plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='X', s=200, label='Cluster Centers')
plt.title("K-means Clustering Results")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()






# Sample data for illustration
X = data
Y = dataframe["Label"]


import numpy as np
from tensorflow.keras.models import Sequential
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

# Reshape the input data to be 3D for compatibility with 1D convolutional layer
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# Build the 1D CNN model
model = Sequential()
model.add(Conv1D(64, 1, activation='relu', input_shape=(X_train.shape[1], 1)))
model.add(GlobalMaxPooling1D())
model.add(Dense(64, activation='relu'))
model.add(Dense(1,activation='sigmoid'))

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print(model.summary())

# # Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# # Evaluate the model on the test set
loss, accuracy = model.evaluate(X_test, y_test)
Acc_CNN = 100-loss
# =====
print('===============')
print('CNN')
print('-----------')
print(f"\nTest Loss: {loss:.4f}, Test Accuracy: {Acc_CNN:.4f}")
print('-----------------------')


# =================================


cm = metrics.confusion_matrix(Class_kmean,Y)

TP=cm[0][0]
TN=cm[0][1]
FP=cm[1][0]
FN=cm[0][1]

Total=(TP+TN+FP+FN)

Pre_cnn=TP/(TP+FP)*100

Sen_cnn=TP/(TP+FN)*100

f1_cnn=(2*Pre_cnn*Sen_cnn)/(Pre_cnn+Sen_cnn)



print()
print("2. Kmeans - PRECISION   =",Pre_cnn,'%' )
print()
print("3. Kmeans - SENSITIVITY =",Sen_cnn,'%' )
print()
print("3. Kmeans - F1 SCORE    =",f1_cnn,'%' )



#HISTOGRAM 
import matplotlib.pyplot as plt
plt.hist(Y)
plt.show() 

#======================= PREDICTION =================================

#attack detection

for i in range(1,10):
    if Class_kmean[i]== 0:
        # print("============================")
        print()
        print([i],' Genuine  ')
        print()
        print("============================")
    else:
        # print("============================")
        print()
        print([i],'Fraud ')
        print()
        print("============================")