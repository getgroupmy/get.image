# Models

`face_detection_yunet_2023mar.onnx`: YuNet face detector from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), MIT licence. get.image uses it only to find the face and crop a photo to passport framing before the portrait is made (`passport_frame` in `service.py`). No faces or images are stored here.
