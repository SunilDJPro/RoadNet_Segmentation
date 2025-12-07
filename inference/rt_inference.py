"""
Real-time Mask R-CNN Inference for Video
Supports both PyTorch and TensorRT backends
Displays segmentation masks with labels on video
"""

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
import time
import argparse
from pathlib import Path
from collections import deque


# Class names (index 0 is background)
CLASS_NAMES = ['background', 'person', 'vehicle', 'motorcycle', 'bicycle']

# Colors for each class (BGR format)
CLASS_COLORS = {
    1: (255, 0, 0),      # person - Blue
    2: (0, 255, 0),      # vehicle - Green
    3: (0, 0, 255),      # motorcycle - Red
    4: (255, 255, 0)     # bicycle - Cyan
}


class MaskRCNNInference:
    """Mask R-CNN inference wrapper"""
    
    def __init__(self, model_path, backend='pytorch', num_classes=5, 
                 conf_threshold=0.5, device='cuda'):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to model (.pth for PyTorch, .trt for TensorRT)
            backend: 'pytorch' or 'tensorrt'
            num_classes: Number of classes
            conf_threshold: Confidence threshold for detections
            device: 'cuda' or 'cpu'
        """
        self.backend = backend
        self.conf_threshold = conf_threshold
        self.device = torch.device(device)
        self.num_classes = num_classes
        
        print(f"\nInitializing {backend} inference engine...")
        
        if backend == 'pytorch':
            self._load_pytorch_model(model_path)
        elif backend == 'tensorrt':
            self._load_tensorrt_model(model_path)
        else:
            raise ValueError(f"Unknown backend: {backend}")
        
        print(f" Model loaded successfully")
    
    def _load_pytorch_model(self, model_path):
        """Load PyTorch model"""
        # Create model
        self.model = maskrcnn_resnet50_fpn(weights=None)
        
        # Replace heads
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(
            in_features, self.num_classes
        )
        
        in_features_mask = self.model.roi_heads.mask_predictor.conv5_mask.in_channels
        self.model.roi_heads.mask_predictor = MaskRCNNPredictor(
            in_features_mask, 256, self.num_classes
        )
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.to(self.device)
        self.model.eval()
    
    def _load_tensorrt_model(self, model_path):
        """Load TensorRT engine"""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
        except ImportError:
            raise ImportError("TensorRT and PyCUDA required for TensorRT backend")
        
        # Load engine
        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        with open(model_path, 'rb') as f:
            self.runtime = trt.Runtime(self.trt_logger)
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        
        # Allocate buffers
        self.inputs = []
        self.outputs = []
        self.bindings = []
        
        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding))
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            
            # Allocate host and device buffers
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            self.bindings.append(int(device_mem))
            
            if self.engine.binding_is_input(binding):
                self.inputs.append({'host': host_mem, 'device': device_mem})
            else:
                self.outputs.append({'host': host_mem, 'device': device_mem})
        
        self.stream = cuda.Stream()
    
    @torch.no_grad()
    def predict_pytorch(self, image):
        """Run inference with PyTorch backend"""
        # Convert to tensor
        img_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        # Run inference
        predictions = self.model(img_tensor)[0]
        
        # Move to CPU
        boxes = predictions['boxes'].cpu().numpy()
        labels = predictions['labels'].cpu().numpy()
        scores = predictions['scores'].cpu().numpy()
        masks = predictions['masks'].cpu().numpy()
        
        # Filter by confidence
        keep_idx = scores >= self.conf_threshold
        
        return {
            'boxes': boxes[keep_idx],
            'labels': labels[keep_idx],
            'scores': scores[keep_idx],
            'masks': masks[keep_idx]
        }
    
    def predict_tensorrt(self, image):
        """Run inference with TensorRT backend"""
        import pycuda.driver as cuda
        
        # Preprocess
        img_resized = cv2.resize(image, (1920, 1080))
        img_tensor = img_resized.transpose(2, 0, 1).astype(np.float32) / 255.0
        img_tensor = np.expand_dims(img_tensor, axis=0)
        
        # Copy input to device
        np.copyto(self.inputs[0]['host'], img_tensor.ravel())
        cuda.memcpy_htod_async(
            self.inputs[0]['device'],
            self.inputs[0]['host'],
            self.stream
        )
        
        # Run inference
        self.context.execute_async_v2(
            bindings=self.bindings,
            stream_handle=self.stream.handle
        )
        
        # Copy output to host
        for output in self.outputs:
            cuda.memcpy_dtoh_async(output['host'], output['device'], self.stream)
        
        self.stream.synchronize()
        
        # Parse outputs (this depends on your model's output format)
        # You may need to adjust this based on your TensorRT engine
        boxes = self.outputs[0]['host']
        labels = self.outputs[1]['host']
        scores = self.outputs[2]['host']
        masks = self.outputs[3]['host']
        
        # Filter by confidence
        keep_idx = scores >= self.conf_threshold
        
        return {
            'boxes': boxes[keep_idx],
            'labels': labels[keep_idx],
            'scores': scores[keep_idx],
            'masks': masks[keep_idx]
        }
    
    def predict(self, image):
        """Run inference (backend agnostic)"""
        if self.backend == 'pytorch':
            return self.predict_pytorch(image)
        elif self.backend == 'tensorrt':
            return self.predict_tensorrt(image)


def apply_mask(image, mask, color, alpha=0.5):
    """Apply colored mask to image"""
    for c in range(3):
        image[:, :, c] = np.where(
            mask > 0.5,
            image[:, :, c] * (1 - alpha) + alpha * color[c],
            image[:, :, c]
        )
    return image


def draw_predictions(image, predictions):
    """Draw masks, boxes, and labels on image"""
    overlay = image.copy()
    
    boxes = predictions['boxes']
    labels = predictions['labels']
    scores = predictions['scores']
    masks = predictions['masks']
    
    # Draw each detection
    for box, label, score, mask in zip(boxes, labels, scores, masks):
        # Get class info
        class_name = CLASS_NAMES[label]
        color = CLASS_COLORS.get(label, (255, 255, 255))
        
        # Apply mask
        if len(mask.shape) == 3:
            mask = mask[0]
        
        # Resize mask to image size
        mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
        overlay = apply_mask(overlay, mask_resized, color, alpha=0.4)
        
        # Draw bounding box
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label_text = f'{class_name}: {score:.2f}'
        (text_width, text_height), _ = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        
        cv2.rectangle(
            overlay,
            (x1, y1 - text_height - 10),
            (x1 + text_width, y1),
            color,
            -1
        )
        
        cv2.putText(
            overlay,
            label_text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
    
    return overlay


def process_video(video_path, model, output_path=None, display=True):
    """Process video with real-time inference"""
    
    print(f"\n{'='*60}")
    print("Starting Real-time Inference")
    print(f"{'='*60}\n")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video info:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {total_frames/fps:.2f}s\n")
    
    # Video writer
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Saving output to: {output_path}\n")
    
    # FPS tracking
    fps_queue = deque(maxlen=30)
    frame_count = 0
    
    print("Press 'q' to quit, 's' to save frame\n")
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            frame_count += 1
            
            # Run inference
            start_time = time.time()
            predictions = model.predict(frame)
            inference_time = time.time() - start_time
            
            # Calculate FPS
            current_fps = 1.0 / inference_time if inference_time > 0 else 0
            fps_queue.append(current_fps)
            avg_fps = np.mean(fps_queue)
            
            # Draw predictions
            output_frame = draw_predictions(frame, predictions)
            
            # Draw info overlay
            info_text = [
                f"Frame: {frame_count}/{total_frames}",
                f"FPS: {avg_fps:.1f}",
                f"Inference: {inference_time*1000:.1f}ms",
                f"Detections: {len(predictions['boxes'])}"
            ]
            
            y_offset = 30
            for text in info_text:
                cv2.putText(
                    output_frame,
                    text,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                y_offset += 30
            
            # Display
            if display:
                cv2.imshow('Mask R-CNN Inference', output_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\nStopping...")
                    break
                elif key == ord('s'):
                    save_path = f'results/frame_{frame_count:06d}.jpg'
                    cv2.imwrite(save_path, output_frame)
                    print(f"Saved frame to {save_path}")
            
            # Write to output video
            if writer:
                writer.write(output_frame)
            
            # Print progress
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"Progress: {progress:.1f}% | FPS: {avg_fps:.1f} | "
                      f"Detections: {len(predictions['boxes'])}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        
        print(f"\n{'='*60}")
        print("Inference Complete")
        print(f"{'='*60}")
        print(f"Processed {frame_count} frames")
        print(f"Average FPS: {np.mean(fps_queue):.2f}")


def main(args):
    """Main inference function"""
    
    # Create results directory
    Path('results').mkdir(exist_ok=True)
    
    # Initialize model
    model = MaskRCNNInference(
        model_path=args.model,
        backend=args.backend,
        num_classes=args.num_classes,
        conf_threshold=args.confidence,
        device=args.device
    )
    
    # Process video
    process_video(
        video_path=args.video,
        model=model,
        output_path=args.output,
        display=not args.no_display
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Real-time Mask R-CNN inference on video'
    )
    
    parser.add_argument('--video', required=True,
                       help='path to input video file')
    parser.add_argument('--model', required=True,
                       help='path to model (.pth or .trt)')
    parser.add_argument('--backend', default='pytorch',
                       choices=['pytorch', 'tensorrt'],
                       help='inference backend')
    parser.add_argument('--output', default=None,
                       help='path to output video (optional)')
    parser.add_argument('--num-classes', default=5, type=int,
                       help='number of classes')
    parser.add_argument('--confidence', default=0.5, type=float,
                       help='confidence threshold')
    parser.add_argument('--device', default='cuda',
                       choices=['cuda', 'cpu'],
                       help='device to use')
    parser.add_argument('--no-display', action='store_true',
                       help='disable display window')
    
    args = parser.parse_args()
    main(args)