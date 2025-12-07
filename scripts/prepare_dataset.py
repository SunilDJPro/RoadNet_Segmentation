"""
Cityscapes to COCO Format Converter
Filters and converts Cityscapes dataset to COCO format for Mask R-CNN training
Focuses on: Vehicles (car, truck, bus, motorcycle, bicycle) and Pedestrians (person, rider)
"""

import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from tqdm import tqdm
import cv2

# Cityscapes classes we care about (ID -> Name)
CITYSCAPES_CLASSES = {
    24: 'person',
    25: 'rider',
    26: 'car',
    27: 'truck',
    28: 'bus',
    32: 'motorcycle',
    33: 'bicycle'
}

# Map to our simplified categories (starting from 1, 0 is background)
CLASS_MAPPING = {
    'person': 1,
    'rider': 1,      # Merge rider into person
    'car': 2,
    'truck': 2,      # Merge truck into car
    'bus': 2,        # Merge bus into car
    'motorcycle': 3,
    'bicycle': 4
}

# Final class names for COCO format
COCO_CLASSES = ['person', 'vehicle', 'motorcycle', 'bicycle']


def load_cityscapes_annotation(json_path):
    """Load Cityscapes polygon annotation file"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def polygon_to_mask(polygon, height, width):
    """Convert polygon to binary mask"""
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon_array = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [polygon_array], 1)
    return mask


def mask_to_rle(binary_mask):
    """Convert binary mask to RLE encoding for COCO format"""
    pixels = binary_mask.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return runs.tolist()


def get_bbox_from_mask(mask):
    """Get bounding box from binary mask"""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    
    if not rows.any() or not cols.any():
        return None
    
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    return [int(cmin), int(rmin), int(cmax - cmin + 1), int(rmax - rmin + 1)]


def convert_cityscapes_to_coco(cityscapes_root, output_dir, split='train'):
    """
    Convert Cityscapes dataset to COCO format
    
    Args:
        cityscapes_root: Path to Cityscapes dataset root
        output_dir: Output directory for COCO format data
        split: 'train' or 'val'
    """
    
    print(f"\n{'='*60}")
    print(f"Converting Cityscapes {split} split to COCO format")
    print(f"{'='*60}\n")
    
    # Paths
    img_dir = Path(cityscapes_root) / 'leftImg8bit' / split
    ann_dir = Path(cityscapes_root) / 'gtFine' / split
    
    output_img_dir = Path(output_dir) / 'images' / split
    output_ann_dir = Path(output_dir) / 'annotations'
    
    output_img_dir.mkdir(parents=True, exist_ok=True)
    output_ann_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize COCO format dictionary
    coco_format = {
        "info": {
            "description": "Cityscapes Dataset - COCO Format",
            "url": "https://www.cityscapes-dataset.com/",
            "version": "1.0",
            "year": 2024,
            "contributor": "Cityscapes",
            "date_created": "2024/12/07"
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": []
    }
    
    # Add categories
    for idx, cat_name in enumerate(COCO_CLASSES, start=1):
        coco_format["categories"].append({
            "id": idx,
            "name": cat_name,
            "supercategory": "object"
        })
    
    image_id = 1
    annotation_id = 1
    
    # Get all cities in the split
    cities = sorted([d.name for d in img_dir.iterdir() if d.is_dir()])
    
    print(f"Found {len(cities)} cities in {split} split")
    
    # Process each city
    for city in cities:
        img_city_dir = img_dir / city
        ann_city_dir = ann_dir / city
        
        # Get all images in the city
        img_files = sorted(img_city_dir.glob('*.png'))
        
        print(f"\nProcessing city: {city} ({len(img_files)} images)")
        
        for img_file in tqdm(img_files, desc=f"{city}"):
            # Get corresponding annotation file
            img_stem = img_file.stem
            ann_file = ann_city_dir / f"{img_stem.replace('leftImg8bit', 'gtFine_polygons')}.json"
            
            if not ann_file.exists():
                print(f"Warning: Annotation not found for {img_file.name}")
                continue
            
            # Load image to get dimensions
            img = Image.open(img_file)
            width, height = img.size
            
            # Copy image to output directory with new naming
            output_img_path = output_img_dir / f"{image_id:06d}.png"
            img.save(output_img_path)
            
            # Add image entry
            coco_format["images"].append({
                "id": image_id,
                "file_name": f"{image_id:06d}.png",
                "height": height,
                "width": width,
                "original_filename": img_file.name
            })
            
            # Load and process annotations
            ann_data = load_cityscapes_annotation(ann_file)
            
            # Process each object in the image
            for obj in ann_data['objects']:
                label = obj['label']
                
                # Skip if not in our target classes
                if label not in CITYSCAPES_CLASSES.values():
                    continue
                
                # Get our category ID
                category_id = CLASS_MAPPING[label]
                
                # Get polygon points
                polygon = obj['polygon']
                
                # Convert to flat list format
                segmentation = [[coord for point in polygon for coord in [point[0], point[1]]]]
                
                # Create binary mask for area and bbox calculation
                binary_mask = polygon_to_mask(polygon, height, width)
                area = int(np.sum(binary_mask))
                
                # Skip very small objects
                if area < 100:
                    continue
                
                # Get bounding box
                bbox = get_bbox_from_mask(binary_mask)
                if bbox is None:
                    continue
                
                # Add annotation
                coco_format["annotations"].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "segmentation": segmentation,
                    "area": area,
                    "bbox": bbox,
                    "iscrowd": 0
                })
                
                annotation_id += 1
            
            image_id += 1
    
    # Save COCO format JSON
    output_json = output_ann_dir / f'instances_{split}.json'
    with open(output_json, 'w') as f:
        json.dump(coco_format, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Conversion complete!")
    print(f"Total images: {len(coco_format['images'])}")
    print(f"Total annotations: {len(coco_format['annotations'])}")
    print(f"Output saved to: {output_json}")
    print(f"{'='*60}\n")
    
    # Print statistics
    print("\nClass distribution:")
    class_counts = defaultdict(int)
    for ann in coco_format['annotations']:
        cat_id = ann['category_id']
        cat_name = COCO_CLASSES[cat_id - 1]
        class_counts[cat_name] += 1
    
    for cat_name, count in sorted(class_counts.items()):
        print(f"  {cat_name}: {count}")


def main():
    """Main function to convert Cityscapes dataset"""
    
    # Update these paths according to your setup
    CITYSCAPES_ROOT = 'data/cityscapes'
    OUTPUT_DIR = 'data/cityscapes_coco'
    
    print("\nCityscapes to COCO Converter")
    print(f"Source: {CITYSCAPES_ROOT}")
    print(f"Output: {OUTPUT_DIR}")
    
    # Check if Cityscapes dataset exists
    if not os.path.exists(CITYSCAPES_ROOT):
        print(f"\nError: Cityscapes dataset not found at {CITYSCAPES_ROOT}")
        print("\nPlease download Cityscapes dataset from:")
        print("  https://www.cityscapes-dataset.com/")
        print("\nRequired files:")
        print("  - leftImg8bit_trainvaltest.zip")
        print("  - gtFine_trainvaltest.zip")
        return
    
    # Convert train split
    convert_cityscapes_to_coco(
        cityscapes_root=CITYSCAPES_ROOT,
        output_dir=OUTPUT_DIR,
        split='train'
    )
    
    # Convert val split
    convert_cityscapes_to_coco(
        cityscapes_root=CITYSCAPES_ROOT,
        output_dir=OUTPUT_DIR,
        split='val'
    )
    
    print("\n Dataset preparation complete!")
    print(f"\nYou can now train with the dataset at: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()