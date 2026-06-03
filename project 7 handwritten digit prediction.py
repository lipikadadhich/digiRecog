
#PROJECT 7 : Hand Written Digit Prediction
import joblib as jb
import pandas as pd
model=jb.load('digit_prediction.pkl')
print('model load successfully',model)
import cv2
img_path=r"C:\Users\Usha\OneDrive\Desktop\extracted img\trainingSet\trainingSet\0\img_728.jpg"
img=cv2.imread(img_path)
cv2.imshow('loaded image',img)
cv2.waitKey(0)
#change the image in the format in which we trained it
img_test=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
img_for_visual=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
img_test=img_test.flatten()
img_test=img_test.reshape(1,-1)
prediction=model.predict(img_test)
print('predicted output:',prediction)
import matplotlib.pyplot as plt
plt.imshow(img_for_visual)
plt.title(f'predicted result:{prediction[0]}')
plt.show()
#plt.imshow(img_test)