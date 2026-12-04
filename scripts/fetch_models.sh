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
# Hand gestures (gestures.py): OpenCV Zoo MediaPipe palm detector + hand landmarks (Apache-2.0).
mkdir -p hand
curl -fL -o hand/palm_detection_mediapipe_2023feb.onnx $HF/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx
curl -fL -o hand/handpose_estimation_mediapipe_2023feb.onnx $HF/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx
# Appearance check (clipid.py): CLIP ViT-B/32, quantized ONNX from Xenova (MIT). Python deps: onnxruntime, tokenizers.
mkdir -p clip
XC=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main
curl -fL -o clip/vision_model_quantized.onnx $XC/onnx/vision_model_quantized.onnx
curl -fL -o clip/text_model_quantized.onnx $XC/onnx/text_model_quantized.onnx
curl -fL -o clip/tokenizer.json $XC/tokenizer.json
