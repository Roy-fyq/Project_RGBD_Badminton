# RGBD 羽毛球实时检测与三维重建系统

本项目采用深度相机Intel Realsense D455相机

## 相机注意事项

必须使用USB3.0（及以上）接口和对应的数据线，不然接受不了相机的视频流。

## 项目具体流程：

本项目的主要思想

```text
D455 color/depth 1280x720@30fps
-> depth 对齐到 color
-> TrackNet 三帧 2D 检测
-> 检测点邻域深度中位数
-> RGBD 反投影得到相机坐标 3D 点
-> EKF 轨迹平滑
-> 物理模型/可选 Transformer 落点预测
```

## 项目结构

```text
Project_RGBD_Badminton/
  main.py                         # RGBD 实时推理主入口
  requirements.txt                # Python 相关依赖
  weights/
    model_best.pt                 # TrackNet V3 检测模型权重，链接如下：https://drive.google.com/file/d/110R3uGBZb3_Ua3_Dqh1vDGTeyB-EI6pj/view?usp=sharing
    camera_trajectory_model.pth   # 可选 Transformer 轨迹/落点预测权重，链接如下：https://drive.google.com/file/d/1WjfSZPu4VoiRFOs5uWiN41CLjoaGoETZ/view?usp=drive_link
  src/
    realsense_camera.py           # D455 color/depth 采集和 depth->color 对齐
    rgbd_reconstruct.py           # 深度取样和 RGBD 反投影
    detect_2d.py                  # TrackNet 三帧推理
    model.py                      # TrackNet 网络结构
    camera_simulation.py          # 相机坐标系 EKF
    landing_predictor.py          # 物理模型落点预测
    trajectory_model.py           # 可选 Transformer 轨迹/落点预测
  tools/
    realsense_bag_intrinsics.py   # 可以从离线保存的bag文件中获取相机的内参
  legacy_stereo/                  # 旧双目/MVSDK/离线脚本归档
```

## Ubuntu 环境

先安装 Intel librealsense，并确认 D455 能被官方工具打开：

```bash
realsense-viewer
```

安装 Python 依赖：

```bash
pip install -r requirements.txt
```

如果使用 GPU，请确认 PyTorch 能检测到 CUDA：

```bash
python3 -c "import torch; print(torch.cuda.is_available())"
```

## 实时运行

默认就是 D455 `1280x720@30fps`：

```bash
python3 main.py --show
```

显式指定参数：

```bash
python3 main.py \
  --rs_width 1280 \
  --rs_height 720 \
  --rs_fps 30 \
  --fps 30 \
  --weights weights/model_best.pt \
  --show
```

使用 CUDA 和半精度：

```bash
python3 main.py --device cuda --half --show
```

如果连接多台 RealSense，指定序列号：

```bash
python3 main.py --rs_serial 1234567890 --show
```

回放 RealSense `.bag` 文件：

```bash
python3 main.py --bag_path data/test.bag --show
```

启用可选 Transformer 轨迹预测：

```bash
python3 main.py \
  --device cuda \
  --trajectory_weights weights/camera_trajectory_model.pth \
  --trajectory_window 20 \
  --show
```

## 输出文件

默认输出目录：

```text
outputs/rgbd_run_YYYYMMDD_HHMMSS/
```

每次运行会写出：

```text
detections_2d.csv
reconstructed_3d.csv
ekf_landing_prediction.csv
```

`detections_2d.csv`：

```text
Frame, U, V, Conf, Visible, Depth, DepthVisible, Reason
```

`reconstructed_3d.csv`：

```text
Frame, U, V, Depth, 3D_X, 3D_Y, 3D_Z, Confidence, Visibility, Reason
```

`ekf_landing_prediction.csv`：

```text
Frame, UsedMeasurement,
EKF_X, EKF_Y, EKF_Z, EKF_VX, EKF_VY, EKF_VZ,
Landing_X, Landing_Y, Landing_Z, Landing_Time,
Model_Landing_X, Model_Landing_Y, Model_Landing_Z,
Model_LogVar_X, Model_LogVar_Y, Model_LogVar_Z
```

## 常用参数

`--rs_width`, `--rs_height`, `--rs_fps`

D455 color/depth 流参数。默认 `1280x720@30fps`。

`--fps`

EKF 使用的时间步帧率。默认 `30`，通常应和 `--rs_fps` 保持一致。

`--depth_roi_radius`

检测点周围取深度的半径。默认 `3`，即约 `7x7` 邻域。

`--min_depth_pixels`

深度邻域内至少需要多少个有效像素。默认 `3`。

`--min_depth`, `--max_depth`

有效深度范围，单位米。

`--depth_filters`

启用 RealSense 空间、时间和补洞滤波。可能提升深度稳定性，但会增加延迟。

`--ground_y`

相机坐标系下的落地平面位置。当前坐标系中 Y 轴向下为正。默认 `0.75`。

`--det_threshold`

TrackNet heatmap 置信度阈值。默认 `0.5`。

## 常见问题

### Python 找不到 `cv2` 或 `pyrealsense2`

先安装依赖：

```bash
pip install -r requirements.txt
```

### D455 无法打开

优先检查：

```text
realsense-viewer 是否能打开相机
是否使用 USB3 接口和合格线材
相机是否被其他程序占用
当前分辨率和帧率是否被设备支持
```
