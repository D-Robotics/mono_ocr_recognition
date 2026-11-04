# mono_ocr_recognition

English | [简体中文](README_cn.md)

mono_ocr_recognition package, [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) algorithm quanti model on RDK platform based on dnn_node. It will be used with [mono_ocr_detection](https://github.com/D-Robotics/mono_ocr_detection) package together。

## Configuration

`config/mono_ocr_recognition_workconfig.json` (edit to match your model / post-process):

```json
{
    "model_file": "./config/ppocrv6_medium_rec_int8_resizer_m_640.hbm",
    "model_name": "ppocrv6_medium_rec_int8_resizer_m_640",
    "char_dict_file": "./config/char_dict.txt",
    "model_input_width": 640,
    "model_input_height": 48,
    "task_num": 4
}
```

## Build

RDK X5: `bash robot_dev_config/build.sh -p X5 -s mono_ocr_recognition`.

RDK S100: `bash robot_dev_config/build.sh -p S100 -s mono_ocr_recognition`.

## Run

- Camera mode (mipi)

```shell
export CAM_TYPE=mipi
source /opt/ros/humble/setup.bash
source ./install/setup.bash
ros2 launch mono_ocr_recognition mono_ocr_recognition.launch.py
```

- Camera mode (usb)

```shell
export CAM_TYPE=usb
source /opt/ros/humble/setup.bash
source ./install/setup.bash
ros2 launch mono_ocr_recognition mono_ocr_recognition.launch.py
```

- Image feedback mode

```shell
export CAM_TYPE=fb
source /opt/ros/humble/setup.bash
source ./install/setup.bash
ros2 launch mono_ocr_recognition mono_ocr_recognition.launch.py
```

## Node ROS parameters

| Parameter | Default | Description |
|---|---|---|
| `config_file` | `config/mono_ocr_recognition_workconfig.json` | JSON config file |
| `feed_type` | `1` | 0: local image, 1: subscribe image |
| `is_shared_mem_sub` | `0` | subscribe `/hbmem_img` via shared memory |
| `resolution` | `1080P` | share mem msg type: `1080P` / `2160P`  |
| `ai_msg_sub_topic_name` | `/hobot_ocr_detection` | AI message sub topic |
| `ai_msg_pub_topic_name` | `/hobot_ocr_recognition` | AI message pub topic |
| `display_full_resolution` | `true` | keep full resolution when display |
| `is_sync_mode` | `0` | whether sync mode |