import glob
import os
import openvino as ov
from os.path import basename
from shutil import copy
"""
这段代码的主要功能是将 onnxmodels 目录下的所有ONNX模型转换为OpenVINO格式，
并复制相关的numpy文件到 openvinomodels 目录下。
这样做的目的是为了在OpenVINO环境中使用这些模型进行推理，从而获得更好的性能。
开放的神经网络交换格式

ONNX（Open Neural Network Exchange）是一种开放的模型表示格式，
允许开发者在不同的深度学习框架之间轻松地迁移模型。它支持多种框架，如 TensorFlow、PyTorch、PaddlePaddle 等。
ONNX 模型文件可以被 OpenVINO 的运行时 API 直接加载和推理，
"""

models=glob.glob("onnxmodels/*.onnx")
os.makedirs("openvinomodels", exist_ok=True)

for m in models:
    print(m)
    ov.save_model(ov.convert_model(m), "openvinomodels/"+basename(m).replace(".onnx", ".xml"))
    print('replace')

positional_encodings=glob.glob("onnxmodels/*.npy")
for pe in positional_encodings:
    print(pe)
    copy(pe, pe.replace("onnxmodels", "openvinomodels"))