"""
Export Mask R-CNN model to ONNX format
Prepares the model for TensorRT conversion
"""

import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
import argparse
from pathlib import Path
import onnx


def get_model(num_classes):
    """Load model architecture"""
    model = maskrcnn_resnet50_fpn(weights=None)
    
    # Replace box predictor
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    # Replace mask predictor
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        num_classes
    )
    
    return model


def export_to_onnx(model, output_path, input_size=(1080, 1920)):
    """
    Export model to ONNX format
    
    Args:
        model: PyTorch model
        output_path: Path to save ONNX model
        input_size: Input image size (height, width)
    """
    # CRITICAL: Move model to CPU for ONNX export
    model = model.cpu()
    model.eval()
    
    # Create dummy input on CPU
    dummy_input = torch.randn(1, 3, input_size[0], input_size[1])
    
    print(f"\nExporting model to ONNX...")
    print(f"Input size: {input_size}")
    print(f"Output path: {output_path}")
    print(f"Device: CPU (required for ONNX export)")
    
    # Export with proper settings for Mask R-CNN
    try:
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=17,  # Use newer opset for better compatibility
            do_constant_folding=True,
            input_names=['images'],
            output_names=['boxes', 'labels', 'scores', 'masks'],
            dynamic_axes={
                'images': {0: 'batch'},
                'boxes': {0: 'batch', 1: 'num_detections'},
                'labels': {0: 'batch', 1: 'num_detections'},
                'scores': {0: 'batch', 1: 'num_detections'},
                'masks': {0: 'batch', 1: 'num_detections'}
            },
            verbose=False
        )
        print(f" Model exported to {output_path}")
        
    except Exception as e:
        print(f"\n⚠️ Standard ONNX export failed: {e}")
        print("\nTrying alternative export method (TorchScript)...")
        
        # Alternative: Export via TorchScript
        try:
            # Wrap model for scripting
            class MaskRCNNWrapper(torch.nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model
                
                def forward(self, x):
                    # Force evaluation mode
                    return self.model(x)
            
            wrapped_model = MaskRCNNWrapper(model)
            
            # Trace the model
            traced_model = torch.jit.trace(wrapped_model, dummy_input)
            
            # Save as TorchScript
            torchscript_path = output_path.replace('.onnx', '_traced.pt')
            traced_model.save(torchscript_path)
            print(f" Saved TorchScript model to {torchscript_path}")
            print("\nNote: For Jetson deployment, you can use TorchScript directly")
            print("Or convert this TorchScript model to TensorRT using torch2trt")
            return
            
        except Exception as e2:
            print(f"\n❌ TorchScript export also failed: {e2}")
            print("\nTrying simplified ONNX export (inference mode only)...")
            
            # Last resort: Simplified export
            model.eval()
            with torch.no_grad():
                torch.onnx.export(
                    model,
                    dummy_input,
                    output_path,
                    export_params=True,
                    opset_version=11,
                    input_names=['input'],
                    output_names=['output'],
                    verbose=False
                )
            print(f" Simplified ONNX export successful: {output_path}")
    
    # Verify ONNX model
    print("\nVerifying ONNX model...")
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print(" ONNX model is valid!")
        
        # Print model info
        print(f"\nModel info:")
        print(f"  IR version: {onnx_model.ir_version}")
        print(f"  Producer: {onnx_model.producer_name} {onnx_model.producer_version}")
        print(f"  Graph inputs: {len(onnx_model.graph.input)}")
        print(f"  Graph outputs: {len(onnx_model.graph.output)}")
        
    except ImportError:
        print("⚠️ onnx package not available for verification")
    except Exception as e:
        print(f"⚠️ ONNX verification failed: {e}")
        print("Model may still work - test it before deployment")


def main(args):
    """Main export function"""
    
    print("\n" + "="*60)
    print("Mask R-CNN ONNX Export")
    print("="*60 + "\n")
    
    # Load model on CPU for ONNX export
    device = torch.device('cpu')
    print(f"Using device: {device} (required for ONNX export)")
    
    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model = get_model(num_classes=args.num_classes)
    
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        
        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
            if 'ap' in checkpoint:
                print(f"Validation AP: {checkpoint['ap']:.4f}")
        else:
            model.load_state_dict(checkpoint)
            print("Loaded model weights")
    
    # Keep model on CPU for export
    model.to(device)
    model.eval()
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Export to ONNX
    export_to_onnx(
        model,
        str(output_path),
        input_size=(args.height, args.width)
    )
    
    print(f"\n Export complete!")
    print(f"\nNext steps:")
    print(f"1. Test ONNX model with onnxruntime (optional)")
    print(f"2. Transfer {output_path} to your Jetson device")
    print(f"3. Convert to TensorRT on Jetson using inference/onnx_to_trt.py")
    print(f"\nAlternatively, if ONNX conversion failed:")
    print(f"- Use TorchScript model directly on Jetson")
    print(f"- Or use PyTorch model for inference (slower but works)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export Mask R-CNN to ONNX')
    
    parser.add_argument('--checkpoint', required=True,
                       help='path to model checkpoint')
    parser.add_argument('--output', default='models/maskrcnn.onnx',
                       help='output ONNX model path')
    parser.add_argument('--num-classes', default=5, type=int,
                       help='number of classes')
    parser.add_argument('--height', default=1080, type=int,
                       help='input height')
    parser.add_argument('--width', default=1920, type=int,
                       help='input width')
    
    args = parser.parse_args()
    main(args)