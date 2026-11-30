#!/bin/sh
# Download the OpenCV DNN models used by faces.py and detect.py.
set -e
cd "$(dirname "$0")/../models" 2>/dev/null || { mkdir -p "$(dirname "$0")/../models"; cd "$(dirname "$0")/../models"; }
HF=https://huggingface.co/opencv
curl -fL -o face_detection_yunet_2023mar.onnx   $HF/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx
curl -fL -o face_recognition_sface_2021dec.onnx $HF/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx
curl -fL -o object_detection_yolox_2022nov.onnx $HF/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx
# Mood (mood.py): OpenCV Zoo expression model + EmotiEffLib (Apache-2.0) emotions/valence/arousal.
curl -fL -o facial_expression_recognition_mobilefacenet_2022july.onnx $HF/facial_expression_recognition/resolve/main/facial_expression_recognition_mobilefacenet_2022july.onnx
curl -fL -o enet_b0_8_va_mtl.onnx https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/main/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx
