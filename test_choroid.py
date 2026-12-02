import os
from glob import glob
from datetime import datetime

import numpy as np
import cv2
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

os.environ["PYTHONHASHSEED"] = str(42)
np.random.seed(42)
tf.random.set_seed(42)
height = 448
width = 832




original_path = r"Original"
choroid = r"Choroid"
dl = r"Deeplearning_Result"
gnd = r"Ground_Truth"

model_path = os.path.join("choroid.h5")
model_cvi_path = os.path.join("cvi.h5")
img_array = sorted(glob(os.path.join(choroid,original_path, "*")))
mask_array = sorted(glob(os.path.join(choroid,gnd, "*")))
model = tf.keras.models.load_model(model_path)
rat = 448/832
now = datetime.now()
file_names = now.strftime("Test %Y.%m.%d_%H.%M.%S")

save_choroid_path = os.path.join(choroid,dl,file_names)
os.makedirs(save_choroid_path, exist_ok=True)

for i, img_path in enumerate(img_array):
    name = os.path.basename(img_path)
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    mask = (cv2.imread(mask_array[i], cv2.IMREAD_COLOR)*[1,0,0]).astype('uint8')
    newH = int((img.shape[1]*rat - img.shape[0])/2)
    img = np.pad(img,((newH,newH),(0,0),(0,0)),'constant',constant_values=0)
    mask = np.pad(mask,((newH,newH),(0,0),(0,0)),'constant',constant_values=0)
    img_height = img.shape[0]
    img_width = img.shape[1]
    img_resized = cv2.resize(img, (width, height), interpolation = cv2.INTER_AREA)
    img_resized = img_resized/255.0
    img_resized = np.expand_dims(img_resized, axis=0)
    p = model.predict(img_resized, verbose=0)[0]
    p = (p * 255).astype('uint8')
    thr, p = cv2.threshold(p, 127, 255, cv2.THRESH_BINARY)
    p = cv2.resize(p, (img_width, img_height), interpolation = cv2.INTER_AREA)
    p3 = cv2.cvtColor(p,cv2.COLOR_GRAY2RGB)
    p38=p3.astype(np.uint8)
    alpha=(p38.copy()*[0,0,1]).astype('uint8')
    alphaVal = 0.75
    merge = cv2.addWeighted(img, alphaVal , alpha, 1-alphaVal, 0)
    merge = cv2.addWeighted(merge, alphaVal , mask, 1-alphaVal, 0)



    cv2.imwrite(os.path.join(save_choroid_path, name), merge)
