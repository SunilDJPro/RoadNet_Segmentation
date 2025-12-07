#!/usr/bin/env python3
"""
Quick Visualization Script
View model predictions on sample images immediately
"""

import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import argparse


CLASS_NAMES = ['background', 'person', 'vehicle', 'motorcycle', 'bicycle']
CLASS_COLORS = {
    1: (0, 0, 255),      # person - Red
    2: (0, 255, 0),      # vehicle - Green
    3: (255, 0, 0),      # motorcycle - Blue
    4: (255, 255, 0)     # bicycle - Yellow
}


def get_model(num_classes, checkpoint_path, device):
    """Load trained model"""
    model = maskrcnn_resnet50_fpn(weights=None)
    
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f" Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
        if 'ap' in checkpoint:
            print(f"   Validation AP: {checkpoint['ap']:.4f}")
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    return model


def apply_mask(image, mask, color, alpha=0.5):
    """Apply colored mask overlay"""
    mask = mask > 0.5
    for c in range(3):
        image[:, :, c] = np.where(
            mask,
            image[:, :, c] * (1 - alpha) + alpha * color[c],
            image[:, :, c]
        )
    return image


@torch.no_grad()
def visualize_image(image_path, model, device, conf_threshold=0.5, save_path=None):
    """Visualize predictions on a single image"""
    
    # Load image
    img = Image.open(image_path).convert('RGB')
    img_tensor = torchvision.transforms.functional.to_tensor(img).unsqueeze(0).to(device)
    
    # Get predictions
    predictions = model(img_tensor)[0]
    
    # Filter by confidence
    keep = predictions['scores'] >= conf_threshold
    boxes = predictions['boxes'][keep].detach().cpu().numpy()
    labels = predictions['labels'][keep].detach().cpu().numpy()
    scores = predictions['scores'][keep].detach().cpu().numpy()
    masks = predictions['masks'][keep].detach().cpu().numpy()
    
    # Convert image to numpy
    img_np = np.array(img)
    overlay = img_np.copy()
    
    # Apply masks
    for mask, label in zip(masks, labels):
        color = CLASS_COLORS.get(label, (255, 255, 255))
        mask_resized = mask[0]
        if mask_resized.shape != img_np.shape[:2]:
            import cv2
            mask_resized = cv2.resize(mask_resized, (img_np.shape[1], img_np.shape[0]))
        overlay = apply_mask(overlay, mask_resized, color, alpha=0.4)
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # Original image
    axes[0].imshow(img_np)
    axes[0].set_title('Original Image', fontsize=16)
    axes[0].axis('off')
    
    # Predictions
    axes[1].imshow(overlay)
    
    # Draw boxes and labels
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        
        color_rgb = np.array(CLASS_COLORS.get(label, (255, 255, 255))) / 255.0
        
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=3, edgecolor=color_rgb, facecolor='none'
        )
        axes[1].add_patch(rect)
        
        label_text = f'{CLASS_NAMES[label]}: {score:.2f}'
        axes[1].text(
            x1, y1 - 5, label_text,
            color='white', fontsize=12, weight='bold',
            bbox=dict(facecolor=color_rgb, alpha=0.8, edgecolor='none', pad=2)
        )
    
    axes[1].set_title(f'Predictions (Threshold: {conf_threshold}) - {len(boxes)} detections', fontsize=16)
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f" Saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()
    
    return len(boxes)


def main(args):
    print("\n" + "="*60)
    print("Quick Visualization Tool")
    print("="*60 + "\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # Load model
    print(f"Loading model from: {args.checkpoint}")
    model = get_model(args.num_classes, args.checkpoint, device)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get images to visualize
    if args.image:
        # Single image
        images = [Path(args.image)]
    else:
        # Multiple images from validation set
        val_img_dir = Path(args.data_dir) / 'images' / 'val'
        images = sorted(list(val_img_dir.glob('*.png')))[:args.num_samples]
    
    print(f"\nProcessing {len(images)} images...")
    print(f"Confidence threshold: {args.confidence}\n")
    
    total_detections = 0
    
    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img_path.name}...", end=' ')
        
        save_path = output_dir / f'prediction_{i:03d}.png'
        num_detections = visualize_image(
            img_path, model, device,
            conf_threshold=args.confidence,
            save_path=save_path
        )
        
        total_detections += num_detections
        print(f"{num_detections} objects detected")
    
    print(f"\n{'='*60}")
    print("Visualization Complete!")
    print(f"{'='*60}")
    print(f"Total images processed: {len(images)}")
    print(f"Total detections: {total_detections}")
    print(f"Average detections per image: {total_detections/len(images):.1f}")
    print(f"\nResults saved to: {output_dir}")
    print("\nTips:")
    print("- If too many detections: increase --confidence (e.g., 0.7)")
    print("- If too few detections: decrease --confidence (e.g., 0.3)")
    print("- Check if masks align properly with objects")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Quick visualization of model predictions')
    
    parser.add_argument('--checkpoint', required=True,
                       help='path to model checkpoint')
    parser.add_argument('--data-dir', default='data/cityscapes_coco',
                       help='path to dataset (for random samples)')
    parser.add_argument('--image', default=None,
                       help='specific image to visualize (optional)')
    parser.add_argument('--output-dir', default='results/quick_viz',
                       help='output directory')
    parser.add_argument('--num-classes', default=5, type=int,
                       help='number of classes')
    parser.add_argument('--confidence', default=0.5, type=float,
                       help='confidence threshold')
    parser.add_argument('--num-samples', default=10, type=int,
                       help='number of random samples to visualize')
    
    args = parser.parse_args()
    main(args)