'''
=============================================================训练主脚本=================================================================
'''
#import time
#from turtledemo.penrose import start
#from tensorflow.keras.models import load_model
from extract import *
from model_complex import *
#from evaluate import *
#from output import *
#import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    try:
        # 初始条件设置
        #start_time = time.time()
        path = "/scratch/fengsz1/TrainData"
        startdate=2022120100
        enddate=2024123100
        predate = 2023120100
        prday = 5
        train_days = 212
        
        #logger.info(f"--------------- {startdate} beginnnnnnnnnnnnnnnn-----------------")
        # 数据提取
        x_train, y_train, mask= data_assemble(path, train_days, startdate, enddate)

        with open('/share/home/fengsz1/zhuanghl/AGT_UNet/output.txt', 'a') as f:
            f.write(f"训练集形状: {x_train.shape}, {y_train.shape}, {mask.shape}\n")
            #f.write(f"测试集形状: {x_test.shape}, {y_test.shape}\n")


        '''data = x_train

        # 获取形状信息
        n_samples, n_row, n_col, n_features = data.shape
        name = ['T2', 'TSK',
                'Q2', 'RAINC', 'RAINNC',
                'WSPD',
                'PBLH', 'HGT', 'XLONG', 'XLAT',
                'CLDFRA',
                'HFX',
                'GRDFLX', 'SWDOWN',
                'LU_INDEX', 'ALBEDO', 'VEGFRA',
                'Initial_CONC', 'EMIS_AREA', 'EMIS_POINT']
        # 创建图像
        plt.figure(figsize=(20, 20))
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
            net = ConvLSTMUNet(input_shape = (24, 152, 216, 45))
            model = net.build_model()

            # station_mask_tensor 形状可为 (1, 152, 216, 1) 或 (152,216,1)
            # 会自动广播到 (B, T, H, W, 1)
            compiled_model = net.compile_model(model, station_mask_tensor, lr=1e-3)

        with open('/share/home/fengsz1/zhuanghl/AGT_UNet/output.txt', 'a') as f:
            f.write(f"\nmodel ok\n")

        history = compiled_model.fit(
                    x_train, y_train,
                    epochs=200,                   # 更大，交给 EarlyStopping 来截断
                    batch_size=2,                 # 如果显存不够就维持 4
                    validation_split=0.1,         # 或者手动划分 val
                    callbacks=[
                        ReduceLROnPlateau(
                            monitor='val_loss',
                            factor=0.5,
                            patience=5,
                            min_lr=1e-7,          # 建议加 min_lr，避免降太低
                            verbose=1
                        ),
                        EarlyStopping(
                            monitor='val_loss',
                            patience=15,          # 可以稍微放宽，避免过早停止
                            restore_best_weights=True,
                            verbose=1
                        ),
                        ModelCheckpoint(
                            filepath='/share/home/fengsz1/zhuanghl/AGT_UNet/model_simple.h5',
                            monitor='val_loss',
                            save_best_only=True,
                            verbose=1
                        )
                    ]
                )

        #plt.figure(figsize=(10, 6))
        #plt.plot(history.history['loss'], label='loss')
        #plt.plot(history.history['val_loss'], label='val_loss')
        #plt.xlabel('Epoch')
        #plt.ylabel('value')
        #plt.legend()
        #plt.grid(True)
        #plt.savefig('/share/home/fengsz1/zhuanghl/AGT_UNet/loss2', dpi=300, bbox_inches='tight')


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