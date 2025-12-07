#!/usr/bin/env python3
"""
Direct PyTorch to TensorRT Conversion using torch2trt
Run this script ON THE JETSON DEVICE

This bypasses ONNX and directly converts PyTorch → TensorRT
Works well with Mask R-CNN!
"""

import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
import argparse
from pathlib import Path
import time


def get_model(num_classes):
    """Load model architecture"""
    model = maskrcnn_resnet50_fpn(weights=None)
    
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    
    return model


def convert_with_torch2trt(model, input_size=(1080, 1920), fp16_mode=True):
    """
    Convert model to TensorRT using torch2trt
    
    Args:
        model: PyTorch model
        input_size: (height, width)
        fp16_mode: Use FP16 precision
    """
    try:
        from torch2trt import torch2trt
    except ImportError:
        print("\n❌ torch2trt not installed!")
        print("\nInstall it with:")
        print("  git clone https://github.com/NVIDIA-AI-IOT/torch2trt")
        print("  cd torch2trt")
        print("  python3 setup.py install")
        return None
    
    print("\n" + "="*60)
    print("Converting PyTorch → TensorRT using torch2trt")
    print("="*60)
    
    # Prepare model
    model = model.cuda().eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, input_size[0], input_size[1]).cuda()
    
    print(f"\nInput size: {input_size}")
    print(f"FP16 mode: {fp16_mode}")
    print(f"\nConverting... (this takes 5-10 minutes)")
    
    start_time = time.time()
    
    try:
        # Convert to TensorRT
        model_trt = torch2trt(
            model,
            [dummy_input],
            fp16_mode=fp16_mode,
            max_workspace_size=1<<30,  # 1GB
            max_batch_size=1
        )
        
        conversion_time = time.time() - start_time
        print(f"\n Conversion successful! ({conversion_time:.1f}s)")
        
        return model_trt
        
    except Exception as e:
        print(f"\n❌ Conversion failed: {e}")
        print("\nTrying with reduced complexity...")
        
        # Try with less aggressive optimization
        model_trt = torch2trt(
            model,
            [dummy_input],
            fp16_mode=fp16_mode,
            max_workspace_size=1<<29,  # 512MB
            max_batch_size=1,
            use_onnx=False
        )
        
        print(f"\n Conversion successful with reduced settings!")
        return model_trt


def benchmark_model(model, model_trt, input_size=(1080, 1920), num_iterations=100):
    """Benchmark PyTorch vs TensorRT"""
    
    print("\n" + "="*60)
    print("Performance Benchmark")
    print("="*60)
    
    dummy_input = torch.randn(1, 3, input_size[0], input_size[1]).cuda()
    
    # Warmup
    print("\nWarming up...")
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy_input)
            if model_trt:
                _ = model_trt(dummy_input)
    
    # Benchmark PyTorch
    print("\nBenchmarking PyTorch model...")
    torch.cuda.synchronize()
    start = time.time()
    
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(dummy_input)
    
    torch.cuda.synchronize()
    pytorch_time = (time.time() - start) / num_iterations
    pytorch_fps = 1.0 / pytorch_time
    
    print(f"  Average inference time: {pytorch_time*1000:.2f} ms")
    print(f"  FPS: {pytorch_fps:.2f}")
    
    # Benchmark TensorRT
    if model_trt:
        print("\nBenchmarking TensorRT model...")
        torch.cuda.synchronize()
        start = time.time()
        
        for _ in range(num_iterations):
            _ = model_trt(dummy_input)
        
        torch.cuda.synchronize()
        trt_time = (time.time() - start) / num_iterations
        trt_fps = 1.0 / trt_time
        
        print(f"  Average inference time: {trt_time*1000:.2f} ms")
        print(f"  FPS: {trt_fps:.2f}")
        
        speedup = pytorch_time / trt_time
        print(f"\n🚀 Speedup: {speedup:.2f}x")
        print(f"   PyTorch: {pytorch_fps:.1f} FPS")
        print(f"   TensorRT: {trt_fps:.1f} FPS")


def main(args):
    """Main conversion function"""
    
    print("\n" + "="*60)
    print("PyTorch to TensorRT Conversion (Jetson)")
    print("="*60)
    
    device = torch.device('cuda')
    
    # Load PyTorch model
    print(f"\nLoading PyTorch model from: {args.checkpoint}")
    model = get_model(num_classes=args.num_classes)
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f" Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
        print(" Loaded model weights")
    
    model = model.cuda().eval()
    
    # Convert to TensorRT
    model_trt = convert_with_torch2trt(
        model,
        input_size=(args.height, args.width),
        fp16_mode=args.fp16
    )
    
    if model_trt is None:
        print("\n❌ Conversion failed!")
        return
    
    # Save TensorRT model
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving TensorRT model to: {output_path}")
    torch.save(model_trt.state_dict(), output_path)
    
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f" Saved! Size: {size_mb:.1f} MB")
    
    # Benchmark
    if args.benchmark:
        benchmark_model(model, model_trt, (args.height, args.width))
    
    print("\n" + "="*60)
    print("Conversion Complete!")
    print("="*60)
    
    print(f"\n TensorRT model ready: {output_path}")
    print(f"\nTo use it:")
    print(f"  python3 inference_trt.py \\")
    print(f"      --video test.mp4 \\")
    print(f"      --model {output_path} \\")
    print(f"      --num-classes {args.num_classes}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Convert PyTorch model to TensorRT using torch2trt'
    )
    
    parser.add_argument('--checkpoint', required=True,
                       help='path to PyTorch checkpoint')
    parser.add_argument('--output', default='models/maskrcnn_trt.pth',
                       help='output TensorRT model path')
    parser.add_argument('--num-classes', default=5, type=int,
                       help='number of classes')
    parser.add_argument('--height', default=1080, type=int,
                       help='input height')
    parser.add_argument('--width', default=1920, type=int,
                       help='input width')
    parser.add_argument('--fp16', action='store_true',
                       help='use FP16 precision')
    parser.add_argument('--benchmark', action='store_true',
                       help='run performance benchmark')
    
    args = parser.parse_args()
    main(args)