import os
from glob import glob

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, MaxPool2D, Conv2DTranspose, Concatenate, Input, UpSampling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger

os.environ["PYTHONHASHSEED"] = str(42)
np.random.seed(42)
tf.random.set_seed(42)

dataset_path = os.path.join("dataset")

def create_dir(path):
  if not os.path.exists(path):
    os.makedirs(path)

def conv_block(inputs, num_filters):
  x = Conv2D(num_filters, 3, padding="same")(inputs)
  x = BatchNormalization()(x)
  x = Activation("relu")(x)

  x = Conv2D(num_filters, 3, padding="same")(x)
  x = BatchNormalization()(x)
  x = Activation("relu")(x)

  return x

def encoder_block(inputs, num_filters):
  x = conv_block(inputs, num_filters)
  p = MaxPool2D((2, 2))(x)
  return x, p

def attention_gate(g, s, num_filters):
  Wg = Conv2D(num_filters, 1, padding = "same")(g)
  Wg = BatchNormalization()(Wg)

  Ws = Conv2D(num_filters, 1, padding = "same")(s)
  Ws = BatchNormalization()(Ws)

  out = Activation("relu")(Wg + Ws)
  out = Conv2D(num_filters, 1, padding = "same")(out)
  out = Activation("sigmoid")(out)

  return out * s


def decoder_block(inputs, skip, num_filters):
  x = Conv2DTranspose(num_filters, (2, 2), strides = 2, padding = "same")(inputs)
  #x = UpSampling2D(interpolation = 'bilinear')(inputs)
  skip = attention_gate(x, skip, num_filters)
  x = Concatenate()([x, skip])
  x = conv_block(x, num_filters)
  return x

def attention_unet(input_shape,reg=0):
  inputs = Input(input_shape)

  s1, p1 = encoder_block(inputs, 64)
  s2, p2 = encoder_block(p1, 128)
  s3, p3 = encoder_block(p2, 256)
  s4, p4 = encoder_block(p3, 512)


  b1 = conv_block(p4, 512)


  d1 = decoder_block(b1, s4, 512)
  d2 = decoder_block(d1, s3, 256)
  d3 = decoder_block(d2, s2, 128)
  d4 = decoder_block(d3, s1, 64)

  outputs = Conv2D(1, 1, padding = "same", activation = "sigmoid")(d4)

  model = Model(inputs, outputs, name = "Attention-UNET")
  return model

def load_data2(path):
  train_x = sorted(glob(os.path.join(path, "train", "images", "*")))
  train_y = sorted(glob(os.path.join(path, "train", "masks", "*")))
  valid_x = sorted(glob(os.path.join(path, "valid", "images", "*")))
  valid_y = sorted(glob(os.path.join(path, "valid", "masks", "*")))

  return (train_x, train_y), (valid_x, valid_y)

def load_data(path, tr = 0.8, val = 0.2, te =0.0, seed=42):
  np.random.seed(seed)
  all_X = np.array(sorted(glob(os.path.join(path, "images", "*"))))
  all_Y = np.array(sorted(glob(os.path.join(path, "masks", "*"))))
  shuffled_indices = np.arange(len(all_X))
  np.random.shuffle(shuffled_indices)
  shuffled_X = all_X[shuffled_indices]
  shuffled_Y = all_Y[shuffled_indices]

  len_train = int(len(shuffled_X) * tr)
  len_valid = int(len(shuffled_X) * val)
  len_test = int(len(shuffled_X) * te)

  train_x = shuffled_X[:len_train]
  train_y = shuffled_Y[:len_train]
  valid_x = shuffled_X[len_train: len_train + len_valid]
  valid_y = shuffled_Y[len_train: len_train + len_valid]
  test_x = shuffled_X[len_train + len_valid :]
  test_y = shuffled_Y[len_train + len_valid :]

  with open(train_paths, 'w') as file:
    for item in train_x:
      file.write("%s\n" % os.path.basename(item))

  with open(valid_paths, 'w') as file:
    for item in valid_x:
      file.write("%s\n" % os.path.basename(item))

  with open(test_paths, 'w') as file:
    for item in test_x:
      file.write("%s\n" % os.path.basename(item))

  return (train_x, train_y), (valid_x, valid_y), (test_x, test_y)

def read_image(path, crop=0, hist =0):
  if(isinstance(path, str) == False):
    path = path.decode()

  if(hist == 1):
    img = cv2.imread(path, 0)
    _,th = cv2.threshold(img,40,255,cv2.THRESH_BINARY)
    m = cv2.bitwise_and(img,th)
    me = cv2.equalizeHist(m)
    img = cv2.cvtColor(me, cv2.COLOR_GRAY2BGR)
  else:
    img = cv2.imread(path, cv2.IMREAD_COLOR)

  rat = height/width
  newH = int((img.shape[1]*rat - img.shape[0])/2)
  img = np.pad(img,((newH,newH),(0,0),(0,0)),'constant',constant_values=0)
  resized = cv2.resize(img, (width, height), interpolation = cv2.INTER_AREA)
  resized = resized/255.0
  return resized


def read_mask(path,crop = 0, hist =0):
  if(isinstance(path, str) == False):
    path = path.decode()
  img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
  rat = height/width
  newH = int((img.shape[1]*rat - img.shape[0])/2)
  img = np.pad(img,((newH,newH),(0,0)),'constant',constant_values=0)
  resized = cv2.resize(img, (width, height), interpolation = cv2.INTER_AREA)
  resized = resized/255.0
  resized = np.expand_dims(resized, axis=-1)
  return resized

def tf_parse(x, y):
  def _parse(x, y):
    x = read_image(x, 0, 0)
    y = read_mask(y, 0, 0)
    return x, y

  x, y = tf.numpy_function(_parse, [x, y], [tf.float64, tf.float64])
  x.set_shape([height, width, 3])
  y.set_shape([height, width, 1])
  return x, y

def tf_parse_crop(x, y):
  def _parse(x, y):
    x = read_image(x, 1, 0)
    y = read_mask(y, 1, 0)
    return x, y

  x, y = tf.numpy_function(_parse, [x, y], [tf.float64, tf.float64])
  x.set_shape([height, width, 3])
  y.set_shape([height, width, 1])
  return x, y

def tf_parse_hist(x, y):
  def _parse(x, y):
    x = read_image(x, 0, 1)
    y = read_mask(y, 0, 1)
    return x, y

  x, y = tf.numpy_function(_parse, [x, y], [tf.float64, tf.float64])
  x.set_shape([height, width, 3])
  y.set_shape([height, width, 1])
  return x, y

def tf_parse_hist_crop(x, y):
  def _parse(x, y):
    x = read_image(x, 1, 1)
    y = read_mask(y, 1, 1)
    return x, y

  x, y = tf.numpy_function(_parse, [x, y], [tf.float64, tf.float64])
  x.set_shape([height, width, 3])
  y.set_shape([height, width, 1])
  return x, y

def tf_dataset(x, y, batch=8 ,crop=0, hist=0):
  dataset = tf.data.Dataset.from_tensor_slices((x, y))
  if(crop == 0 and hist == 0):
    dataset = dataset.map(tf_parse, num_parallel_calls=tf.data.AUTOTUNE)
  elif(crop == 1 and hist == 0):
    dataset = dataset.map(tf_parse_crop, num_parallel_calls=tf.data.AUTOTUNE)
  elif(crop == 0 and hist == 1):
    dataset = dataset.map(tf_parse_hist, num_parallel_calls=tf.data.AUTOTUNE)
  elif(crop == 1 and hist == 1):
    dataset = dataset.map(tf_parse_hist_crop, num_parallel_calls=tf.data.AUTOTUNE)

  dataset = dataset.batch(batch)
  dataset = dataset.prefetch(tf.data.AUTOTUNE)
  return dataset

def cross_validation(dataset_path, names, hyperparameters,percent = 1):

  for i,name in enumerate(names):
    print(name)
    global batch_size, lr, epochs, height, width, crop, hist_enh, files_dir, train_paths, valid_paths, test_paths
    files_dir = os.path.join("logs", name)
    if not os.path.exists(files_dir):
      os.makedirs(files_dir)
    model_file = os.path.join(files_dir, "model.h5")
    log_file = os.path.join(files_dir, "logs.csv")
    train_paths = os.path.join(files_dir, "train.txt")
    valid_paths = os.path.join(files_dir, "valid.txt")
    test_paths = os.path.join(files_dir, "test.txt")


    batch_size = hyperparameters[i][0]
    lr = hyperparameters[i][1]
    epochs = hyperparameters[i][2]
    height = hyperparameters[i][3]
    width = hyperparameters[i][4]
    crop = hyperparameters[i][5]
    hist_enh = hyperparameters[i][6]

    train_per = percent*0.8
    valid_per = percent*0.15
    test_per = percent*0.0

    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = load_data(dataset_path,tr=train_per,val = valid_per, te = test_per)
    print(f"Train: {len(train_x)} - {len(train_y)}")
    print(f"Valid: {len(valid_x)} - {len(valid_y)}")
    print(f"Valid: {len(test_x)} - {len(test_y)}")
    train_dataset = tf_dataset(train_x, train_y, batch=batch_size, crop = crop, hist = hist_enh)
    valid_dataset = tf_dataset(valid_x, valid_y, batch=batch_size, crop = crop, hist = hist_enh)
    input_shape = (height, width, 3)

    model = attention_unet(input_shape)
    opt = tf.keras.optimizers.Adam(lr)
    model.compile(loss = "binary_crossentropy", optimizer=opt, metrics=["acc",tf.keras.metrics.MeanAbsoluteError(),tf.keras.metrics.BinaryIoU(name='IoU'),tf.keras.metrics.AUC()])
    callbacks = [
      ModelCheckpoint(model_file, verbose=1, save_best_only=True),
      ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=4),
      CSVLogger(log_file),
      EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=False)
    ]

    model.fit(
      train_dataset,
      validation_data=valid_dataset,
      epochs=epochs,
      callbacks=callbacks
    )

names = ['v_att_d6_h0','v_att_d6_h1']
hyperparameters = [[8,1e-4,100,448,832,0,0],[8,1e-4,100,448,832,0,1]]
cross_validation(dataset_path, names, hyperparameters, percent=1)
