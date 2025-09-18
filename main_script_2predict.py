'''
=============================================================预测主脚本=================================================================
'''
from extract_2pre import *

from output import *
from tensorflow.keras.models import load_model
import time
from turtledemo.penrose import start
import numpy as np
from model import *

if __name__ == "__main__":
    try:
        # 初始条件设置
        start_time = time.time()
        path = os.getenv('WorkDir')
        startdate=os.getenv('SDateDir')
        enddate=int(startdate) + 100
        #xlon = xr.open_dataset('/share/home/fengsz1/zhuanghl/RAPASv2_ensrf/ensrfv2/working_origin/'+startdate+'/WRFCMAQ/42/WRFCMAQ_27km_hourly_'+str(int(startdate)//100)+'.nc').XLON[0,0]
        xlon = xr.open_dataset('/share/home/fengsz1/zhuanghl/RAPASv2_ensrf/ensrfv2/working_origin/2024123100/WRFCMAQ/42/WRFCMAQ_27km_hourly_20241231.nc').XLON[:,0]
        xlat = xr.open_dataset('/share/home/fengsz1/zhuanghl/RAPASv2_ensrf/ensrfv2/working_origin/2024123100/WRFCMAQ/42/WRFCMAQ_27km_hourly_20241231.nc').XLAT[:,0]
        xlon = np.expand_dims(xlon, axis=1)
        xlat = np.expand_dims(xlat, axis=1)
        # 数据提取
        x_test, mask = data_assemble_step1(path)
        with open('/share/home/fengsz1/zhuanghl/output.txt', 'a') as f:
            f.write(f"\n预测格式：{x_test.shape}, {mask.shape}\n")

        #模型导入
        station_mask_tensor = tf.constant(mask, dtype=tf.float32)
        compiled_model=load_model('/share/home/fengsz1/zhuanghl/AGT_UNet/model_182.h5', custom_objects={"<lambda>": loss_fn})

        y_pred = compiled_model.predict(x_test)
        with open('/share/home/fengsz1/zhuanghl/output.txt', 'a') as f:
            f.write(f"predict done\n")

        # 输出结果:日期-WRFCMAQ-集合-文件
        y_pred = np.expm1(y_pred) / (1000 * 46 / 22.4)

        y_pred = np.transpose(y_pred, (0, 3, 1, 2))
        with open('/share/home/fengsz1/zhuanghl/output.txt', 'a') as f:
            f.write(f"数据格式：{y_pred.shape}\n")

        with open('/share/home/fengsz1/zhuanghl/output.txt', 'a') as f:
            f.write(f"开始输出\n")
        count = 0
        sd = int(startdate)
        chunks = np.split(y_pred, 41, axis=0)

        while (count < 1):
            WRFCMAQ_path = os.path.join(path, 'WRFCMAQ')
            os.makedirs(WRFCMAQ_path, exist_ok=True)
            for i in range(41):
                folder_name = os.path.join(WRFCMAQ_path, f"{i + 1:02d}")
                os.makedirs(folder_name, exist_ok=True)

                #TFLAG
                tflag_data = tflag_num(str(startdate))
                #NO2
                #sample_data = np.expand_dims(y_pred[i], axis=0)
                sample_data = chunks[i]

                # 定义 DataArray 并直接添加变量属性
                TSTEP = 25
                LAY = 1
                ROW = 152
                COL = 216
                ds = xr.Dataset(
                    {
                        "TFLAG": (["TSTEP", "VAR", "DATE-TIME"], tflag_data, {
                            "units": "<YYYYDDD,HHMMSS>",
                            "long_name": "TFLAG",
                            "var_desc": "Timestep-valid flags:  (1) YYYYDDD or (2) HHMMSS"
                        }),
                        "NO2": (["TSTEP", "LAY", "ROW", "COL"], sample_data, {
                            "long_name": 'NO2',
                            "units": 'ppmV',
                            "var_desc": "NO2[1]"
                        }),
                        "XLON": (["TSTEP", "LAY", "ROW", "COL"], xlon, {
                            "long_name": 'XLON',
                            "units": 'DEGREES',
                            "var_desc": 'LON[2]'
                        }),
                        "XLAT": (["TSTEP", "LAY", "ROW", "COL"], xlat, {
                            "long_name": "XLAT",
                            "units": "DEGREES",
                            "var_desc": "LAT[2]"
                        })
                    }
                )

                # 写出时确保不添加其他维度变量
                encoding = {
                    "TFLAG": {"_FillValue": None},
                    "NO2": {"_FillValue": -9.999e36},
                    "XLON": {"_FillValue": -9.999e36},
                    "XLAT": {"_FillValue": -9.999e36}
                }
                nc_file_path = os.path.join(folder_name, f"WRFCMAQ_27km_hourly_{str(sd // 100)}.nc")
                ds.to_netcdf(nc_file_path, encoding=encoding)

            count += 1
           
        end_time = time.time()
        with open('/share/home/fengsz1/zhuanghl/output.txt', 'a') as f:
            f.write(f"工作时间：{end_time - start_time:.2f}秒\n")
    except Exception as e:
        with open('/share/home/fengsz1/zhuanghl/error.txt', 'a') as f:
            f.write(f"{str(e)}\n")

