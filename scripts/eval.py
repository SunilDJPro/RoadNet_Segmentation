"""
Quick Evaluation Script
Test your trained model and generate performance metrics
"""

import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from PIL import Image
import numpy as np
import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class CityscapesDataset(torch.utils.data.Dataset):
    """Dataset loader for evaluation"""
    def __init__(self, root, annotation_file):
        self.root = Path(root)
        self.coco = COCO(annotation_file)
        self.ids = list(sorted(self.coco.imgs.keys()))
        
        # Filter images with annotations
        self.ids = [img_id for img_id in self.ids 
                   if len(self.coco.getAnnIds(imgIds=img_id)) > 0]
    
    def __getitem__(self, index):
        img_id = self.ids[index]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = self.root / img_info['file_name']
        img = Image.open(img_path).convert("RGB")
        
        # Convert to tensor
        img = torchvision.transforms.functional.to_tensor(img)
        
        return img, img_id
    
    def __len__(self):
        return len(self.ids)


def get_model(num_classes):
    """Load model architecture"""
    model = maskrcnn_resnet50_fpn(weights=None)
    
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    
    return model


def visualize_predictions(image, predictions, gt_boxes=None, save_path=None):
    """Visualize predictions with ground truth"""
    fig, ax = plt.subplots(1, figsize=(12, 8))
    
    # Convert tensor to numpy if needed
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy()
    
    ax.imshow(image)
    
    # Draw predictions
    boxes = predictions['boxes']
    labels = predictions['labels']
    scores = predictions['scores']
    
    CLASS_NAMES = ['bg', 'person', 'vehicle', 'motorcycle', 'bicycle']
    
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=2, edgecolor='red', facecolor='none'
        )
        ax.add_patch(rect)
        
        label_text = f'{CLASS_NAMES[label]}: {score:.2f}'
        ax.text(x1, y1-5, label_text, color='red', fontsize=10,
               bbox=dict(facecolor='white', alpha=0.7))
    
    # Draw ground truth if provided
    if gt_boxes is not None:
        for box in gt_boxes:
            x1, y1, x2, y2 = box
            width = x2 - x1
            height = y2 - y1
            
            rect = patches.Rectangle(
                (x1, y1), width, height,
                linewidth=2, edgecolor='green', facecolor='none',
                linestyle='--'
            )
            ax.add_patch(rect)
    
    ax.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


@torch.no_grad()
def evaluate_model(model, data_loader, device, coco_gt, conf_threshold=0.5):
    """Evaluate model and return metrics"""
    model.eval()
    
    coco_results = []
    
    print("\nRunning inference on validation set...")
    for images, img_ids in tqdm(data_loader):
        images = [img.to(device) for img in images]
        outputs = model(images)
        
        for img_id, output in zip(img_ids, outputs):
            boxes = output['boxes'].cpu().numpy()
            scores = output['scores'].cpu().numpy()
            labels = output['labels'].cpu().numpy()
            masks = output['masks'].cpu().numpy()
            
            # Filter by confidence
            keep = scores >= conf_threshold
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]
            masks = masks[keep]
            
            for box, score, label, mask in zip(boxes, scores, labels, masks):
                x1, y1, x2, y2 = box
                width = x2 - x1
                height = y2 - y1
                
                mask_binary = mask[0] > 0.5
                
                from pycocotools import mask as mask_utils
                rle = mask_utils.encode(np.asfortranarray(mask_binary.astype(np.uint8)))
                rle['counts'] = rle['counts'].decode('utf-8')
                
                coco_results.append({
                    'image_id': int(img_id),
                    'category_id': int(label),
                    'bbox': [float(x1), float(y1), float(width), float(height)],
                    'score': float(score),
                    'segmentation': rle
                })
    
    if len(coco_results) == 0:
        print("No predictions made!")
        return None
    
    # Save results
    temp_json = 'temp_eval_results.json'
    with open(temp_json, 'w') as f:
        json.dump(coco_results, f)
    
    # COCO evaluation
    print("\nRunning COCO evaluation...")
    coco_dt = coco_gt.loadRes(temp_json)
    coco_eval = COCOeval(coco_gt, coco_dt, 'segm')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    # Clean up
    os.remove(temp_json)
    
    # Collect metrics
    metrics = {
        'AP': coco_eval.stats[0],
        'AP50': coco_eval.stats[1],
        'AP75': coco_eval.stats[2],
        'AP_small': coco_eval.stats[3],
        'AP_medium': coco_eval.stats[4],
        'AP_large': coco_eval.stats[5],
        'AR_max1': coco_eval.stats[6],
        'AR_max10': coco_eval.stats[7],
        'AR_max100': coco_eval.stats[8],
        'AR_small': coco_eval.stats[9],
        'AR_medium': coco_eval.stats[10],
        'AR_large': coco_eval.stats[11],
    }
    
    # Per-class metrics
    print("\nPer-class AP:")
    CLASS_NAMES = ['person', 'vehicle', 'motorcycle', 'bicycle']
    for idx, cat_name in enumerate(CLASS_NAMES, start=1):
        coco_eval_class = COCOeval(coco_gt, coco_dt, 'segm')
        coco_eval_class.params.catIds = [idx]
        coco_eval_class.evaluate()
        coco_eval_class.accumulate()
        coco_eval_class.summarize()
        metrics[f'AP_{cat_name}'] = coco_eval_class.stats[0]
        print(f"  {cat_name}: {metrics[f'AP_{cat_name}']:.4f}")
    
    return metrics, coco_results


def main(args):
    """Main evaluation function"""
    
    print("\n" + "="*60)
    print("Mask R-CNN Model Evaluation")
    print("="*60 + "\n")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # Load model
    print(f"Loading model from: {args.checkpoint}")
    model = get_model(num_classes=args.num_classes)
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    # Load dataset
    val_img_dir = Path(args.data_dir) / 'images' / 'val'
    val_ann_file = Path(args.data_dir) / 'annotations' / 'instances_val.json'
    
    print(f"\nLoading validation dataset...")
    dataset = CityscapesDataset(
        val_img_dir,
        val_ann_file
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        collate_fn=lambda x: tuple(zip(*x))
    )
    
    print(f"Validation set size: {len(dataset)}")
    
    # Evaluate
    coco_gt = dataset.coco
    metrics, results = evaluate_model(
        model, data_loader, device, coco_gt,
        conf_threshold=args.confidence
    )
    
    # Print summary
    print("\n" + "="*60)
    print("Evaluation Summary")
    print("="*60)
    print(f"\nOverall Metrics:")
    print(f"  AP (IoU=0.50:0.95): {metrics['AP']:.4f}")
    print(f"  AP50 (IoU=0.50): {metrics['AP50']:.4f}")
    print(f"  AP75 (IoU=0.75): {metrics['AP75']:.4f}")
    print(f"\nBy Object Size:")
    print(f"  AP Small: {metrics['AP_small']:.4f}")
    print(f"  AP Medium: {metrics['AP_medium']:.4f}")
    print(f"  AP Large: {metrics['AP_large']:.4f}")
    print(f"\nRecall:")
    print(f"  AR @ 1 det: {metrics['AR_max1']:.4f}")
    print(f"  AR @ 10 det: {metrics['AR_max10']:.4f}")
    print(f"  AR @ 100 det: {metrics['AR_max100']:.4f}")
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_file = output_dir / 'evaluation_results.json'
    with open(results_file, 'w') as f:
        json.dump({
            'metrics': metrics,
            'num_images': len(dataset),
            'num_detections': len(results),
            'confidence_threshold': args.confidence
        }, f, indent=2)
    
    print(f"\n Results saved to: {results_file}")
    
    # Visualize samples
    if args.visualize:
        print(f"\nGenerating visualizations...")
        vis_dir = output_dir / 'visualizations'
        vis_dir.mkdir(exist_ok=True)
        
        # Visualize first N samples
        for i in range(min(args.num_vis, len(dataset))):
            img, img_id = dataset[i]
            
            # Get predictions
            img_tensor = img.unsqueeze(0).to(device)
            predictions = model(img_tensor)[0]
            
            # Filter by confidence
            keep = predictions['scores'] >= args.confidence
            predictions = {
                'boxes': predictions['boxes'][keep].detach().cpu().numpy(),
                'labels': predictions['labels'][keep].detach().cpu().numpy(),
                'scores': predictions['scores'][keep].detach().cpu().numpy()
            }
            
            # Get ground truth
            ann_ids = coco_gt.getAnnIds(imgIds=img_id)
            anns = coco_gt.loadAnns(ann_ids)
            gt_boxes = np.array([ann['bbox'] for ann in anns])
            
            # Convert bbox format
            if len(gt_boxes) > 0:
                gt_boxes[:, 2] += gt_boxes[:, 0]
                gt_boxes[:, 3] += gt_boxes[:, 1]
            
            # Visualize
            save_path = vis_dir / f'sample_{i+1:03d}.png'
            visualize_predictions(img, predictions, gt_boxes, save_path)
        
        print(f" Saved {args.num_vis} visualizations to: {vis_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Mask R-CNN model')
    
    parser.add_argument('--checkpoint', required=True,
                       help='path to model checkpoint')
    parser.add_argument('--data-dir', default='data/cityscapes_coco',
                       help='path to dataset')
    parser.add_argument('--output-dir', default='results/evaluation',
                       help='output directory')
    parser.add_argument('--num-classes', default=5, type=int,
                       help='number of classes')
    parser.add_argument('--confidence', default=0.5, type=float,
                       help='confidence threshold')
    parser.add_argument('--visualize', action='store_true',
                       help='generate visualizations')
    parser.add_argument('--num-vis', default=10, type=int,
                       help='number of samples to visualize')
    
    args = parser.parse_args()
    main(args)