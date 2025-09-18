'''
=============================================================训练主脚本=================================================================
'''
#import time
#from turtledemo.penrose import start
#from tensorflow.keras.models import load_model
from extract_origin_day import *
from model import *
#from evaluate import *
#from output import *
#import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import CSVLogger

if __name__ == "__main__":
    try:
        # 初始条件设置
        #start_time = time.time()
        path = "/scratch/fengsz1/TrainData"
        startdate=2022120100
        enddate=2024022900
        predate = 2023120100
        prday = 5
        train_days = 152
        
        #logger.info(f"--------------- {startdate} beginnnnnnnnnnnnnnnn-----------------")
        # 数据提取
        x_train, y_train, x_val, y_val, mask= data_assemble(path, train_days, startdate, enddate)

        with open('/share/home/fengsz1/zhuanghl/AGT_UNet/output.txt', 'a') as f:
            f.write(f"训练集形状: {x_train.shape}, {y_train.shape}, {mask.shape}\n")
            f.write(f"测试集形状: {x_val.shape}, {y_val.shape}\n")

        # 创建图像
        '''plt.figure(figsize=(20, 20))
        for i in range(n_features):
            feature_data = data[:, :, :, i].reshape(-1)  # 展平为一维向量
            plt.subplot(5, 4, i + 1)  # 6行3列的子图，适合18个特征
            plt.hist(feature_data, bins=50, color='#3E5D70', edgecolor='black')
            plt.title(name[i])
            plt.xlabel('Value')
            plt.ylabel('Frequency')

        plt.tight_layout()
        plt.savefig('/share/home/fengsz1/zhuanghl/AGT_UNet/x_train', dpi=300, bbox_inches='tight')'''

        # 模型学习-验证-保存
        station_mask_tensor = tf.constant(mask, dtype=tf.float32)

        np.random.seed(42)
        strategy = tf.distribute.MirroredStrategy()
        #compiled_model=load_model('/share/home/fengsz1/zhuanghl/AGT_UNet/model_182.h5', custom_objects={"<lambda>": loss_fn})
        with strategy.scope():
            norm_layer = layers.Normalization(axis=-1)
            norm_layer.adapt(x_train)  # 只在训练集上统计 mean/std，不在验证集和测试集上，避免数据泄露

            unet_model = CustomUNet(input_shape=(159, 219, 45), norm_layer=norm_layer)
            model = unet_model.build_model()
            compiled_model = unet_model.compile_model(model, station_mask_tensor)
            
        with open('/share/home/fengsz1/zhuanghl/AGT_UNet/output.txt', 'a') as f:
            f.write(f"\nmodel ok\n")

        train_gen = DataGenerator(x_train, y_train, batch_size=4, patch_size=(128, 128), augment=True)
        val_gen = DataGenerator(x_val, y_val, batch_size=4, patch_size=(128, 128), augment=False)

        history = compiled_model.fit(
            train_gen,
            epochs=200,
            validation_data=val_gen,
            callbacks=[
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-7,
                    verbose=1
                ),
                EarlyStopping(
                    monitor='val_loss',
                    patience=20,
                    restore_best_weights=True,
                    verbose=1
                ),
                ModelCheckpoint(
                    filepath='/share/home/fengsz1/zhuanghl/AGT_UNet/model_lajiversion.h5',
                    monitor='val_loss',
                    save_best_only=True,
                    verbose=1
                ),
                CSVLogger('/share/home/fengsz1/zhuanghl/AGT_UNet/train_log.csv', append=True),
                TensorBoard(log_dir='/share/home/fengsz1/zhuanghl/AGT_UNet/logs', histogram_freq=1)
            ]
        )

        #plt.figure(figsize=(10, 6))
        #plt.plot(history.history['loss'], label='loss')
        #plt.plot(history.history['val_loss'], label='val_loss')
        #plt.xlabel('Epoch')
        #plt.ylabel('value')
        #plt.legend()
        #plt.grid(True)
        #plt.savefig('/share/home/fengsz1/zhuanghl/AGT_UNet/loss', dpi=300, bbox_inches='tight')


        '''y_pred = compiled_model.predict(x_train)
        y_test = y_train
        #基础评估
        r, ioa, mae, mb, rmse, mabp = calculate_metrics(y_pred, y_test)
        with open('/share/home/fengsz1/zhuanghl/AGT_UNet/output.txt', 'a') as f:
            f.write(f"\n从上往下：R,IOA,MAE,SMAE,ME:\n{r}\n{ioa}\n{mae}\n{mb}\n{rmse}\n{mabp}\n")
        #VIF
        vif_scores = calculate_vif(x_train)
        high_vif_features = np.where(vif_scores > 10)[0]
        with open('/share/home/fengsz1/zhuanghl/AGT_UNet/output.txt', 'a') as f:
            f.write(f"\n各特征的方差膨胀因子(VIF)：\n")
            for i, vif in enumerate(vif_scores):
                f.write(f"特征 {i+1}: {vif:.4f}\n")
            if len(high_vif_features) > 0:
                f.write("\n特别：以下特征存在多重共线性问题(VIF > 10)：\n")
                for feature in high_vif_features:
                    f.write(f"特征 {feature+1}: {vif_scores[feature]:.4f}\n")
            else:
                f.write("\n所有特征的VIF值均小于10，多重共线性问题不显著。\n")
        #PFI
        val_split = 0.2
        split_idx = int(x_train.shape[0] * (1 - val_split))
        x_val, y_val = x_train[split_idx:], y_train[split_idx:]
        feature_names = [ i+1 for i in range(20)]
        importance_results = permutation_importance(compiled_model, x_val, y_val, feature_names)
        with open('/share/home/fengsz1/zhuanghl/AGT_UNet/output.txt', 'a') as f:
            f.write("\n Feature Importance(top->down):\n")
            for feature, imp in importance_results:
                f.write(f"{feature}: {imp:.4f}\n")
        #cross validation
        cross_validation = cross_validate_model(x_test, y_test, compiled_model, 28)
        with open('/share/home/fengsz1/zhuanghl/AGT_UNet/output.txt', 'a') as f:
            f.write("\n cv results\n")
            for cross_name, cross_value in cross_validation.items():
                f.write(f"{cross_name}: {cross_value:}\n")

        count = 0
        while (predate <= enddate):
            WRFCMAQ_path = os.path.join('/share/home/fengsz1/zhuanghl/AGT_UNet/'+str(predate), 'WRFCMAQ')
            os.makedirs(WRFCMAQ_path)
            for i in range(int(y_pred.shape[0] / prday)):
                folder_name = os.path.join(WRFCMAQ_path, f"{i + 1:02d}")
                os.makedirs(folder_name, exist_ok=True)

                # 定义 DataArray 并直接添加变量属性
                sample_data = y_pred[i + count * 23]
                tflag_data = tflag_num(str(predate))

                da_tflag = xr.DataArray(
                    tflag_data,
                    dims=["TSTEP", "VAR", "DATE-TIME"],
                    coords={"TSTEP": tflag_data[:, 0, 0], "VAR": tflag_data[0, :, 0], "DATE-TIME": tflag_data[0, 0, :]},
                    attrs={
                        "units": "<YYYYDDD,HHMMSS>",
                        "long_name": "TFLAG",
                        "var_desc": "Timestep-valid flags:  (1) YYYYDDD or (2) HHMMSS"
                    }
                )
                da_no2 = xr.DataArray(
                    sample_data,
                    dims=["ROW", "COL", "LAY"],
                    coords={"ROW": sample_data[:, 0, 0], "COL": sample_data[0, :, 0], "LAY": sample_data[0, 0, :]},
                    attrs={
                        "long_name": "NO2",
                        "units": "ppmV",
                        "var_desc": "NO2[1]"
                    }
                )

                ds = xr.Dataset({
                    "TFLAG": da_tflag,
                    "NO2": da_no2
                })
                nc_file_path = os.path.join(folder_name, f"WRFCMAQ_27km_hourly_{int(predate / 100)}.nc")
                ds.to_netcdf(nc_file_path)

            predate += 100
            count += 1

        #end_time1 = time.time()
        #with open('/share/home/fengsz1/zhuanghl/AGT_UNet/output.txt', 'a') as f:
            #f.write(f"工作时间：{end_time1 - start_time:.2f}秒")
        #logger.info(f"---------------train ooooooooooooooover-----------------")
        #logger.info(f"总运行时间: {end_time - start_time:.2f}秒")'''
        
    except Exception as e:
        with open('/share/home/fengsz1/zhuanghl/AGT_UNet/error.txt', 'a') as f:
            f.write(f"\n{str(e)}\n")
    #logger.error(f"报错: {str(e)}")