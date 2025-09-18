import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import Sequence

def loss_fn(y_true, y_pred, station_mask_tensor, delta=1.0):
    y_pred = tf.image.resize(y_pred, tf.shape(y_true)[1:3], method="bilinear")

    error = y_true - y_pred
    abs_error = tf.abs(error)

    huber_loss = tf.where(abs_error < delta,
                          0.5 * tf.square(error),
                          delta * (abs_error - 0.5 * delta))

    mask_resized = tf.image.resize(station_mask_tensor, tf.shape(y_true)[1:3], method="nearest")

    weights = 1.0 + 2.0 * mask_resized
    return tf.reduce_mean(weights * huber_loss)

############--------------------------------loss---------------------------------#############
class CustomUNet:

    def __init__(self, input_shape=(), norm_layer=None):
        self.input_shape = input_shape
        self.norm_layer = norm_layer

    def residual_block(self, x, filters):
        shortcut = x

        # 主分支
        x = layers.Conv2D(filters, 3, padding='same', kernel_initializer='he_normal')(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

        x = layers.Conv2D(filters, 3, padding='same', kernel_initializer='he_normal')(x)
        x = layers.BatchNormalization()(x)

        # 如果 shortcut 的通道数不等于 filters，则用 1×1 卷积调整
        if shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, 1, padding='same', kernel_initializer='he_normal')(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)

        # 残差相加
        x = layers.Add()([x, shortcut])
        x = layers.ReLU()(x)

        return x

    def safe_concat(self, a, b):
        target_shape = tf.shape(a)[1:3]
        b_resized = tf.image.resize(b, target_shape, method="bilinear")
        return layers.Concatenate()([a, b_resized])

    def resize_and_concat(self, up, skip):
        """自动调整 skip 连接的尺寸以匹配上采样"""
        up_shape = tf.shape(up)[1:3]
        skip_resized = tf.image.resize(skip, up_shape, method="bilinear")
        return layers.Concatenate()([up, skip_resized])

    def conv_block(self, x, filters, kernel_size=(3, 3), strides=(1, 1),
                   use_batch_norm=True, activation='relu', dropout=0.4):
        """通用卷积块：卷积+归一化+激活"""
        x = layers.Conv2D(filters, kernel_size, padding="same", strides=strides,
                          kernel_initializer="he_normal",
                          kernel_regularizer=regularizers.l2(5e-3))(x)
        if use_batch_norm:
            x = layers.BatchNormalization()(x)
        if activation == 'relu':
            x = layers.ReLU()(x)
        elif activation == 'leaky_relu':
            x = layers.LeakyReLU(alpha=0.2)(x)
        x = layers.Dropout(dropout)(x)
        return x

    def transposed_conv_block(self, x, filters):
        """转置卷积上采样块"""
        x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)
        x = layers.Conv2D(filters, kernel_size=(3, 3), padding='same', kernel_initializer='he_normal')(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(alpha=0.2)(x)
        return x

    def build_model(self):
        inputs = layers.Input(shape=self.input_shape)
        if self.norm_layer is not None:
            x = self.norm_layer(inputs)
        else:
            x = inputs

        # ------------------------- 编码器（下采样） -------------------------
        conv = self.conv_block(x, 16)  # (152,216,32)

        conv0 = self.conv_block(x, 32)  # (152,216,32)

        conv_down0 = self.conv_block(conv0, 32, strides=(2, 2))
        pool_down0 = layers.MaxPooling2D((2, 2))(conv0)
        conv02 = self.safe_concat(conv_down0, pool_down0)
        conv02 = layers.Conv2D(32, (1, 1), padding='same', activation='relu')(conv02)

        conv1 = self.conv_block(conv02, 64)  # 下采样 → (76, 108, 128)

        conv_down1 = self.conv_block(conv1, 64, strides=(2, 2))
        pool_down1 = layers.MaxPooling2D((2, 2))(conv1)
        conv12 = self.safe_concat(conv_down1, pool_down1)
        conv12 = layers.Conv2D(64, (1, 1), padding='same', activation='relu')(conv12)

        conv2 = self.conv_block(conv12, 128)  # 下采样 → (76, 108, 128)

        conv_down2 = self.conv_block(conv2, 128, strides=(2, 2))
        pool_down2 = layers.MaxPooling2D((2, 2))(conv2)
        conv22 = self.safe_concat(conv_down2, pool_down2)
        conv22 = layers.Conv2D(128, (1, 1), padding='same', activation='relu')(conv22)

        # ------------------------- 解码器（上采样） -------------------------
        up1 = self.transposed_conv_block(conv22, 128)  # 上采样 → (78, 108, 256)
        merge1 = self.resize_and_concat(up1, conv2)
        merge1 = self.conv_block(merge1, 64)

        up2 = self.transposed_conv_block(merge1, 64)  # → (280, 280, 128)
        merge2 = self.resize_and_concat(up2, conv1)
        merge2 = self.conv_block(merge2,32)

        up3 = self.transposed_conv_block(merge2, 32)
        merge3 = self.resize_and_concat(up3, conv0)
        merge3 = self.residual_block(merge3, 16)

        outputs = layers.Conv2D(1, (1, 1), activation='softplus')(merge3)

        outputs = layers.Lambda(
            lambda t: tf.image.resize(t, size=(self.input_shape[0], self.input_shape[1]), method="bilinear")
        )(outputs)

        model = models.Model(inputs=inputs, outputs=outputs)

        return model

    def compile_model(self, model, station_mask_tensor):
        # 传函数引用，而不是直接执行
        model.compile(
            optimizer=optimizers.Adam(learning_rate=3e-4),
            loss=lambda y_true, y_pred: loss_fn(y_true, y_pred, station_mask_tensor)
        )
        return model

class DataGenerator(Sequence):
    def __init__(self, x, y, batch_size=8, patch_size=(128,128),
                 augment=True, shuffle=True):
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.augment = augment
        self.shuffle = shuffle
        self.indices = np.arange(len(x))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __getitem__(self, idx):
        batch_indices = self.indices[idx*self.batch_size:(idx+1)*self.batch_size]
        X, Y = [], []
        for i in batch_indices:
            x_sample, y_sample = self.random_crop(self.x[i], self.y[i])
            if self.augment:
                x_sample, y_sample = self.augment_fn(x_sample, y_sample)
            X.append(x_sample)
            Y.append(y_sample)
        return np.array(X), np.array(Y)

    def random_crop(self, x_sample, y_sample):
        """滑窗随机裁剪"""
        h, w = x_sample.shape[:2]
        ph, pw = self.patch_size
        top = np.random.randint(0, h - ph + 1)
        left = np.random.randint(0, w - pw + 1)
        x_crop = x_sample[top:top+ph, left:left+pw, :]
        y_crop = y_sample[top:top+ph, left:left+pw, :]
        return x_crop, y_crop

    def augment_fn(self, x, y):
        """增强操作"""
        if np.random.rand() < 0.5:  # 左右翻转
            x = np.flip(x, axis=1)
            y = np.flip(y, axis=1)
        if np.random.rand() < 0.5:  # 上下翻转
            x = np.flip(x, axis=0)
            y = np.flip(y, axis=0)
        if np.random.rand() < 0.5:  # 加噪声
            noise = np.random.normal(0, 0.01, x.shape)
            x = x + noise
        return x, y