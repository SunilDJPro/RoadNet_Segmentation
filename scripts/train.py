"""
Mask R-CNN Training Script for Road Segmentation
Fine-tunes pre-trained Mask R-CNN (ResNet-50-FPN) on Cityscapes dataset
Optimized for 12GB VRAM with mixed precision training
"""

import os
import torch
import torch.utils.data
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import numpy as np
from PIL import Image
import json
from pathlib import Path
import time
from tqdm import tqdm
import argparse


class CityscapesDataset(torch.utils.data.Dataset):
    """
    Custom dataset for Cityscapes in COCO format
    """
    def __init__(self, root, annotation_file):
        self.root = Path(root)
        self.coco = COCO(annotation_file)
        self.ids = list(sorted(self.coco.imgs.keys()))
        
        # Filter out images with no annotations
        self.ids = [img_id for img_id in self.ids 
                   if len(self.coco.getAnnIds(imgIds=img_id, iscrowd=None)) > 0]
        
        print(f"Loaded {len(self.ids)} images with annotations")
    
    def __getitem__(self, index):
        coco = self.coco
        img_id = self.ids[index]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        
        # Load image
        img_info = coco.loadImgs(img_id)[0]
        img_path = self.root / img_info['file_name']
        img = Image.open(img_path).convert("RGB")
        
        # Convert PIL image to tensor
        img = torchvision.transforms.functional.to_tensor(img)
        
        # Get annotations
        num_objs = len(anns)
        boxes = []
        labels = []
        masks = []
        areas = []
        iscrowd = []
        
        for ann in anns:
            # Bounding box
            xmin, ymin, width, height = ann['bbox']
            xmax = xmin + width
            ymax = ymin + height
            boxes.append([xmin, ymin, xmax, ymax])
            
            # Label
            labels.append(ann['category_id'])
            
            # Mask
            mask = coco.annToMask(ann)
            masks.append(mask)
            
            # Area and crowd flag
            areas.append(ann['area'])
            iscrowd.append(ann.get('iscrowd', 0))
        
        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        masks = torch.as_tensor(np.array(masks), dtype=torch.uint8)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)
        
        image_id = torch.tensor([img_id])
        
        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": image_id,
            "area": areas,
            "iscrowd": iscrowd
        }
        
        return img, target
    
    def __len__(self):
        return len(self.ids)


def get_model(num_classes, pretrained=True):
    """
    Load Mask R-CNN model with ResNet-50-FPN backbone
    
    Args:
        num_classes: Number of classes (including background)
        pretrained: Whether to use COCO pre-trained weights
    """
    if pretrained:
        # Load pre-trained model on COCO
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        model = maskrcnn_resnet50_fpn(weights=weights)
    else:
        model = maskrcnn_resnet50_fpn(weights=None)
    
    # Get number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    # Replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    # Get number of input features for the mask classifier
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    
    # Replace the mask predictor with a new one
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        num_classes
    )
    
    return model


def train_one_epoch(model, optimizer, data_loader, device, epoch, scaler):
    """Train for one epoch"""
    model.train()
    
    total_loss = 0
    loss_dict_total = {
        'loss_classifier': 0,
        'loss_box_reg': 0,
        'loss_mask': 0,
        'loss_objectness': 0,
        'loss_rpn_box_reg': 0
    }
    
    pbar = tqdm(data_loader, desc=f"Epoch {epoch}")
    
    for images, targets in pbar:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Mixed precision training
        with torch.cuda.amp.autocast():
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
        
        # Backward pass with gradient scaling
        optimizer.zero_grad()
        scaler.scale(losses).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Track losses
        total_loss += losses.item()
        for key, value in loss_dict.items():
            if key in loss_dict_total:
                loss_dict_total[key] += value.item()
        
        # Update progress bar
        pbar.set_postfix({'loss': f'{losses.item():.4f}'})
    
    # Calculate average losses
    num_batches = len(data_loader)
    avg_total_loss = total_loss / num_batches
    avg_loss_dict = {k: v / num_batches for k, v in loss_dict_total.items()}
    
    return avg_total_loss, avg_loss_dict


@torch.no_grad()
def evaluate(model, data_loader, device, coco_gt):
    """Evaluate model using COCO metrics"""
    model.eval()
    
    coco_results = []
    
    for images, targets in tqdm(data_loader, desc="Evaluating"):
        images = [img.to(device) for img in images]
        
        outputs = model(images)
        
        # Convert predictions to COCO format
        for target, output in zip(targets, outputs):
            image_id = target['image_id'].item()
            
            boxes = output['boxes'].cpu().numpy()
            scores = output['scores'].cpu().numpy()
            labels = output['labels'].cpu().numpy()
            masks = output['masks'].cpu().numpy()
            
            for box, score, label, mask in zip(boxes, scores, labels, masks):
                # Convert box to COCO format [x, y, width, height]
                x1, y1, x2, y2 = box
                width = x2 - x1
                height = y2 - y1
                
                # Binary mask
                mask = mask[0] > 0.5
                
                # RLE encoding
                from pycocotools import mask as mask_utils
                rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
                rle['counts'] = rle['counts'].decode('utf-8')
                
                coco_results.append({
                    'image_id': image_id,
                    'category_id': int(label),
                    'bbox': [float(x1), float(y1), float(width), float(height)],
                    'score': float(score),
                    'segmentation': rle
                })
    
    # Evaluate
    if len(coco_results) == 0:
        print("No predictions to evaluate!")
        return {}
    
    # Save temporary results
    temp_json = 'temp_results.json'
    with open(temp_json, 'w') as f:
        json.dump(coco_results, f)
    
    # Load results with error handling
    try:
        coco_dt = coco_gt.loadRes(temp_json)
    except KeyError as e:
        print(f"\nWarning: COCO format missing field: {e}")
        print("Attempting to fix...")
        
        # Add missing fields to ground truth
        if 'info' not in coco_gt.dataset:
            coco_gt.dataset['info'] = {
                "description": "Cityscapes Dataset",
                "version": "1.0",
                "year": 2024
            }
        if 'licenses' not in coco_gt.dataset:
            coco_gt.dataset['licenses'] = []
        
        # Try again
        coco_dt = coco_gt.loadRes(temp_json)
    
    # Run evaluation
    coco_eval = COCOeval(coco_gt, coco_dt, 'segm')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    # Clean up
    os.remove(temp_json)
    
    stats = {
        'AP': coco_eval.stats[0],
        'AP50': coco_eval.stats[1],
        'AP75': coco_eval.stats[2],
        'AP_small': coco_eval.stats[3],
        'AP_medium': coco_eval.stats[4],
        'AP_large': coco_eval.stats[5],
    }
    
    return stats


def main(args):
    """Main training function"""
    
    print("\n" + "="*60)
    print("Mask R-CNN Training for Road Segmentation")
    print("="*60 + "\n")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB\n")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Dataset paths
    train_img_dir = Path(args.data_dir) / 'images' / 'train'
    val_img_dir = Path(args.data_dir) / 'images' / 'val'
    train_ann_file = Path(args.data_dir) / 'annotations' / 'instances_train.json'
    val_ann_file = Path(args.data_dir) / 'annotations' / 'instances_val.json'
    
    # Load datasets
    print("Loading datasets...")
    dataset_train = CityscapesDataset(
        train_img_dir,
        train_ann_file
    )
    
    dataset_val = CityscapesDataset(
        val_img_dir,
        val_ann_file
    )
    
    # Data loaders
    data_loader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=lambda x: tuple(zip(*x)),
        pin_memory=True
    )
    
    data_loader_val = DataLoader(
        dataset_val,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=lambda x: tuple(zip(*x)),
        pin_memory=True
    )
    
    # Model
    print(f"\nBuilding model with {args.num_classes} classes...")
    model = get_model(num_classes=args.num_classes, pretrained=args.pretrained)
    model.to(device)
    
    # Optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.lr_step_size,
        gamma=args.lr_gamma
    )
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler()
    
    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Mixed precision: Enabled\n")
    
    best_ap = 0.0
    training_history = []
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        # Train
        avg_loss, loss_dict = train_one_epoch(
            model, optimizer, data_loader_train, device, epoch, scaler
        )
        
        # Update learning rate
        lr_scheduler.step()
        
        epoch_time = time.time() - start_time
        
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Total Loss: {avg_loss:.4f}")
        print(f"  Loss Classifier: {loss_dict['loss_classifier']:.4f}")
        print(f"  Loss Box Reg: {loss_dict['loss_box_reg']:.4f}")
        print(f"  Loss Mask: {loss_dict['loss_mask']:.4f}")
        print(f"  Time: {epoch_time:.2f}s")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Evaluate every N epochs
        if epoch % args.eval_freq == 0:
            print(f"\nEvaluating on validation set...")
            coco_gt = dataset_val.coco
            stats = evaluate(model, data_loader_val, device, coco_gt)
            
            print(f"\nValidation Results (Epoch {epoch}):")
            print(f"  AP (IoU=0.50:0.95): {stats['AP']:.4f}")
            print(f"  AP50 (IoU=0.50): {stats['AP50']:.4f}")
            print(f"  AP75 (IoU=0.75): {stats['AP75']:.4f}")
            
            # Save best model
            if stats['AP'] > best_ap:
                best_ap = stats['AP']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'ap': best_ap,
                }, output_dir / 'best_model.pth')
                print(f"   New best model saved! (AP: {best_ap:.4f})")
        
        # Save checkpoint
        if epoch % args.save_freq == 0:
            checkpoint_path = output_dir / f'checkpoint_epoch_{epoch}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")
        
        # Save history
        training_history.append({
            'epoch': epoch,
            'loss': avg_loss,
            'loss_dict': loss_dict,
            'lr': optimizer.param_groups[0]['lr']
        })
        
        print("-" * 60)
    
    # Save final model
    final_model_path = output_dir / 'final_model.pth'
    torch.save(model.state_dict(), final_model_path)
    print(f"\n Training complete! Final model saved: {final_model_path}")
    
    # Save training history
    history_path = output_dir / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    print(f"Training history saved: {history_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Mask R-CNN on Cityscapes')
    
    # Data
    parser.add_argument('--data-dir', default='data/cityscapes_coco',
                       help='path to dataset')
    parser.add_argument('--output-dir', default='models',
                       help='path to save outputs')
    
    # Model
    parser.add_argument('--num-classes', default=5, type=int,
                       help='number of classes (including background)')
    parser.add_argument('--pretrained', default=True, type=bool,
                       help='use pre-trained model')
    
    # Training
    parser.add_argument('--epochs', default=40, type=int,
                       help='number of epochs')
    parser.add_argument('--batch-size', default=2, type=int,
                       help='batch size (2-4 for 12GB VRAM)')
    parser.add_argument('--workers', default=12, type=int,
                       help='number of data loading workers')
    
    # Optimizer
    parser.add_argument('--lr', default=0.005, type=float,
                       help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float,
                       help='momentum')
    parser.add_argument('--weight-decay', default=0.0005, type=float,
                       help='weight decay')
    parser.add_argument('--lr-step-size', default=3, type=int,
                       help='decrease lr every step-size epochs')
    parser.add_argument('--lr-gamma', default=0.1, type=float,
                       help='decrease lr by a factor of lr-gamma')
    
    # Misc
    parser.add_argument('--eval-freq', default=2, type=int,
                       help='evaluate every N epochs')
    parser.add_argument('--save-freq', default=5, type=int,
                       help='save checkpoint every N epochs')
    
    args = parser.parse_args()
    
    main(args)