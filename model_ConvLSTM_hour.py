import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, optimizers

# --------- 可选：你的自定义损失 ----------
def loss_fn(y_true, y_pred, station_mask_tensor, alpha=3.0):
    # y_true, y_pred: (B, T, H, W, 1)
    # station_mask_tensor: (1, H, W, 1) 或 (H, W, 1)
    # 这里用稳健一点的加权MSE：普通=1，站点=1+alpha
    weight = 1.0 + alpha * station_mask_tensor  # 会自动在 batch/time 维广播
    mse = tf.square(y_true - y_pred)
    return tf.reduce_mean(weight * mse)

class ConvLSTMUNet:
    def __init__(self, input_shape):
        """
        input_shape = (T, H, W, C)
        例如 (24, 152, 216, 45)
        """
        self.input_shape = input_shape

    # --------- 时间分布的2D卷积块 ----------
    def td_conv_block(self, x, filters, k=3, s=1, dropout=0.1):
        x = layers.TimeDistributed(
            layers.Conv2D(
                filters, k, strides=s, padding="same",
                kernel_initializer="he_normal",
                kernel_regularizer=regularizers.l2(1e-4)
            )
        )(x)
        x = layers.TimeDistributed(layers.BatchNormalization())(x)
        x = layers.TimeDistributed(layers.ReLU())(x)
        if dropout and dropout > 0:
            x = layers.TimeDistributed(layers.Dropout(dropout))(x)
        return x

    # --------- ConvLSTM 编码块 ----------
    def convlstm_block(self, x, filters, k=3, dropout=0.1):
        x = layers.ConvLSTM2D(
            filters, (k, k), padding="same",
            return_sequences=True,  # 关键：保持时间维
            kernel_initializer="he_normal",
            kernel_regularizer=regularizers.l2(1e-4)
        )(x)
        x = layers.TimeDistributed(layers.BatchNormalization())(x)
        x = layers.TimeDistributed(layers.ReLU())(x)
        if dropout and dropout > 0:
            x = layers.TimeDistributed(layers.Dropout(dropout))(x)
        return x

    # --------- Inception-like（时间分布版） ----------
    def inception_td(self, x, filters):
        b1 = layers.TimeDistributed(layers.Conv2D(filters, 1, padding='same', activation='relu'))(x)

        b3 = layers.TimeDistributed(layers.Conv2D(filters, 1, padding='same', activation='relu'))(x)
        b3 = layers.TimeDistributed(layers.Conv2D(filters, 3, padding='same', activation='relu'))(b3)

        b5 = layers.TimeDistributed(layers.Conv2D(filters, 1, padding='same', activation='relu'))(x)
        b5 = layers.TimeDistributed(layers.Conv2D(filters, 5, padding='same', activation='relu'))(b5)

        bp = layers.TimeDistributed(layers.MaxPooling2D(3, strides=1, padding='same'))(x)
        bp = layers.TimeDistributed(layers.Conv2D(filters, 1, padding='same', activation='relu'))(bp)

        out = layers.Concatenate(axis=-1)([b1, b3, b5, bp])
        return out

    # --------- 注意力门控（时间分布版，返回 x + x*psi） ----------
    def attention_gate_td(self, g, x):
        # g, x: (B, T, H, W, Cg/Cx)
        filters = int(x.shape[-1])
        g1 = layers.TimeDistributed(layers.Conv2D(filters, 1, padding='same'))(g)
        g1 = layers.TimeDistributed(layers.BatchNormalization())(g1)

        x1 = layers.TimeDistributed(layers.Conv2D(filters, 1, padding='same'))(x)
        x1 = layers.TimeDistributed(layers.BatchNormalization())(x1)

        psi = layers.Add()([g1, x1])
        psi = layers.TimeDistributed(layers.Activation('relu'))(psi)
        psi = layers.TimeDistributed(layers.Conv2D(1, 1, padding='same'))(psi)
        psi = layers.TimeDistributed(layers.Activation('sigmoid'))(psi)

        gated = layers.Multiply()([x, psi])
        return layers.Add()([x, gated])

    # --------- 反卷积上采样（时间分布版） ----------
    def td_deconv(self, x, filters):
        x = layers.TimeDistributed(
            layers.Conv2DTranspose(
                filters, 3, strides=2, padding='same',
                kernel_initializer='he_normal'
            )
        )(x)
        x = layers.TimeDistributed(layers.BatchNormalization())(x)
        x = layers.TimeDistributed(layers.LeakyReLU(alpha=0.2))(x)
        return x

    def build_model(self):
        inputs = layers.Input(shape=self.input_shape)  # (T,H,W,C)

        # 可选：逐时刻归一化（更稳），避免预处理层不支持时间维
        x = layers.TimeDistributed(layers.LayerNormalization(axis=-1))(inputs)

        # ---------------- Encoder：ConvLSTM + 下采样 ----------------
        # Stage 0
        x0 = self.td_conv_block(x, 32)            # (T,152,216,32)
        # 也可直接从 ConvLSTM 开始
        e0 = self.convlstm_block(x0, 32)          # (T,152,216,32)
        p0 = layers.TimeDistributed(layers.MaxPooling2D(2))(e0)  # (T,76,108,32)

        # Stage 1
        e1 = self.convlstm_block(p0, 64)          # (T,76,108,64)
        # Inception（可选，放轻一点）
        e1 = self.inception_td(e1, 32)            # 通道增到 ~128
        e1 = layers.TimeDistributed(layers.Conv2D(64, 1, padding='same', activation='relu'))(e1)
        p1 = layers.TimeDistributed(layers.MaxPooling2D(2))(e1)  # (T,38,54,64)

        # Stage 2
        e2 = self.convlstm_block(p1, 128)         # (T,38,54,128)
        p2 = layers.TimeDistributed(layers.MaxPooling2D(2))(e2)  # (T,19,27,128)

        # Bottleneck
        b  = self.convlstm_block(p2, 256)         # (T,19,27,256)

        # ---------------- Decoder：TimeDistributed 上采样 + 注意力 + 融合 ----------------
        # Up 1
        u1   = self.td_deconv(b, 128)             # (T,38,54,128)
        att1 = self.attention_gate_td(u1, e2)     # 对 e2 做门控
        m1   = layers.Concatenate(axis=-1)([u1, att1])
        m1   = self.td_conv_block(m1, 128)

        # Up 2
        u2   = self.td_deconv(m1, 64)             # (T,76,108,64)
        att2 = self.attention_gate_td(u2, e1)     # 对 e1 做门控
        m2   = layers.Concatenate(axis=-1)([u2, att2])
        m2   = self.td_conv_block(m2, 64)

        # Up 3
        u3   = self.td_deconv(m2, 32)             # (T,152,216,32)
        att3 = self.attention_gate_td(u3, e0)     # 对 e0 做门控
        m3   = layers.Concatenate(axis=-1)([u3, att3])
        m3   = self.td_conv_block(m3, 32)

        # ---------------- FPN-like 多尺度融合（逐时刻） ----------------
        P3 = layers.TimeDistributed(layers.UpSampling2D(4))(m1)      # from (38,54)
        P2 = layers.TimeDistributed(layers.UpSampling2D(2))(m2)      # from (76,108)
        P1 = u3                                                     # (152,216)

        P3 = layers.TimeDistributed(layers.Conv2D(32, 1, padding='same'))(P3)
        P2 = layers.TimeDistributed(layers.Conv2D(32, 1, padding='same'))(P2)
        P1 = layers.TimeDistributed(layers.Conv2D(32, 1, padding='same'))(P1)
        M3 = layers.TimeDistributed(layers.Conv2D(32, 1, padding='same'))(m3)

        fusion = layers.Concatenate(axis=-1)([P3, P2, P1, M3])       # (T,152,216,128)
        fusion = self.td_conv_block(fusion, 64)

        # 输出 24 帧
        outputs = layers.TimeDistributed(
            layers.Conv2D(1, 1, padding='same', activation='linear')
        )(fusion)  # (B, T, H, W, 1)

        model = models.Model(inputs=inputs, outputs=outputs)
        return model

    def compile_model(self, model, station_mask_tensor, lr=1e-3):
        model.compile(
            optimizer=optimizers.Adam(learning_rate=lr),
            loss=lambda y_true, y_pred: loss_fn(y_true, y_pred, station_mask_tensor)
        )
        return model