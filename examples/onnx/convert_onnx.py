from ultralytics import YOLO

# main
if __name__ == "__main__":

    # Load a YOLO26 model
    model = YOLO("./yolo26n-cls.pt")

    # Export the model to ONNX format
    model.export(format="onnx")  # creates 'yolo26n.onnx'

    # Export an INT8-quantized ONNX model with calibration data
    model.export(format="onnx", quantize=8, val=False)  # creates 'yolo26n_int8.onnx'