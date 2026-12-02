import os
import copy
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


def get_vasc_with_threshold(image,mask):
    resultImg = copy.deepcopy(mask)
    originalImg = copy.deepcopy(image)
    resultImg=cv2.cvtColor(resultImg,cv2.COLOR_BGR2GRAY)
    ret, resultImg = cv2.threshold(resultImg, 50, 255, 0)
    cnt, hierarchy = cv2.findContours(resultImg, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    maxCnt = max(cnt, key = cv2.contourArea)
    resultImg=resultImg*0
    cv2.drawContours(resultImg, [maxCnt], -1, (255), thickness=-1)
    originalImg=cv2.cvtColor(originalImg,cv2.COLOR_BGR2GRAY)

    img=cv2.bitwise_and(originalImg,originalImg,mask=resultImg)
    img = cv2.equalizeHist(img)
    all = np.sum(resultImg)
    thresh = 255 - cv2.ximgproc.niBlackThreshold(img, maxValue=255, type=cv2.THRESH_BINARY_INV, blockSize=33, k=0.3)
    kernel = np.ones((2, 2), np.uint8)
    opened_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    dilated_img = cv2.dilate(opened_img, kernel, iterations=1)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dilated_img, connectivity=8)
    cleaned_image = np.zeros_like(thresh)
    for label in range(1, len(stats)):
        area = stats[label, cv2.CC_STAT_AREA]
        if area >= 60:
            cleaned_image[labels == label] = 255
    resultN=cv2.bitwise_and(img,img,mask=cleaned_image)
    niBgr = cv2.cvtColor(resultN, cv2.COLOR_GRAY2BGR)
    threshInv=cv2.bitwise_not(cleaned_image)
    threshInv=cv2.bitwise_and(threshInv,threshInv,mask=resultImg)
    threshInv = cv2.morphologyEx(threshInv, cv2.MORPH_OPEN, kernel)
    threshInv = (cv2.cvtColor(threshInv, cv2.COLOR_GRAY2BGR)*[0,0,1]).astype('uint8')
    alphaVal = 0.8 
    vessel = cv2.addWeighted(image, alphaVal , threshInv, 1-alphaVal, 0)
    ves = np.sum(threshInv)
    cvi_index = ves/all
    place = int(img.shape[1]/4 + 100)
    cv2.putText(vessel, 'CVI Index = {:.2f}'.format(cvi_index), (place, 24) , cv2.FONT_HERSHEY_SIMPLEX , 0.5,(0, 255, 0) , 1, cv2.LINE_AA)

    return vessel, cvi_index



read_path = r"Original"
choroid = r"Choroid"
vascular = r"Vascular"
dl = r"Deeplearning_Result"
thresh = r"Threshold_Result"

model_path = os.path.join("choroid.h5")
model_cvi_path = os.path.join("cvi.h5")
img_array = sorted(glob(os.path.join(read_path, "*")))
model = tf.keras.models.load_model(model_path)
model_v = tf.keras.models.load_model(model_cvi_path)
rat = 448/832
now = datetime.now()
file_names = now.strftime("%Y.%m.%d_%H.%M.%S")

save_choroid_path = os.path.join(choroid,dl,file_names)
os.makedirs(save_choroid_path, exist_ok=True)

save_dl_path = os.path.join(vascular,dl,file_names)
os.makedirs(save_dl_path, exist_ok=True)

save_thresh_path = os.path.join(vascular,thresh,file_names)
os.makedirs(save_thresh_path, exist_ok=True)


for x in img_array:
    name = os.path.basename(x)
    print('name:',name)
    img = cv2.imread(x, cv2.IMREAD_COLOR)
    newH = int((img.shape[1]*rat - img.shape[0])/2)
    img = np.pad(img,((newH,newH),(0,0),(0,0)),'constant',constant_values=0)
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

    p_v = model_v.predict(img_resized, verbose=0)[0]
    p_v = (p_v * 255).astype('uint8')
    thr, p_v = cv2.threshold(p_v, 127, 255, cv2.THRESH_BINARY)
    p_v = cv2.resize(p_v, (img_width, img_height), interpolation = cv2.INTER_AREA)
    alpha_v = (cv2.cvtColor(p_v,cv2.COLOR_GRAY2RGB)*[0,0,1]).astype('uint8')


    to_cvi=cv2.bitwise_and(p_v,p)
    ves = (to_cvi > 0).astype('uint8')
    chor = (p > 0).astype('uint8')
    deep_cvi = ves.sum()/chor.sum()

    alphaVal = 0.7
    merge = cv2.addWeighted(img, alphaVal , alpha, 1-alphaVal, 0)
    alphaVal_v = 0.8
    merge_v = cv2.addWeighted(img, alphaVal_v , alpha_v, 1-alphaVal_v, 0)

    place = int(merge_v.shape[1]/4 + 100)
    cv2.putText(merge_v, 'CVI Index = {:.2f}'.format(deep_cvi), (place, 24) , cv2.FONT_HERSHEY_SIMPLEX , 0.5,(0, 255, 0) , 1, cv2.LINE_AA)


    vessel, cvi = get_vasc_with_threshold(img,p38)
    

    cv2.imwrite(os.path.join(save_choroid_path, name), merge)
    cv2.imwrite(os.path.join(save_dl_path, name), merge_v)
    cv2.imwrite(os.path.join(save_thresh_path, name), vessel)
