#!/usr/bin/env python3
"""
EMERGENCY FIX for COCO evaluation error
Run this NOW: python emergency_fix.py
"""

import json
from pathlib import Path

def fix_coco_annotations():
    """Add missing 'info' field to COCO annotations"""
    
    ann_dir = Path('data/cityscapes_coco/annotations')
    
    if not ann_dir.exists():
        print("Error: annotations directory not found!")
        return False
    
    for ann_file in ['instances_train.json', 'instances_val.json']:
        filepath = ann_dir / ann_file
        
        if not filepath.exists():
            print(f"Warning: {ann_file} not found, skipping...")
            continue
        
        print(f"Fixing {ann_file}...")
        
        # Load existing annotations
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Add missing fields if they don't exist
        if 'info' not in data:
            data['info'] = {
                "description": "Cityscapes Dataset - COCO Format",
                "url": "https://www.cityscapes-dataset.com/",
                "version": "1.0",
                "year": 2024,
                "contributor": "Cityscapes",
                "date_created": "2024/12/07"
            }
        
        if 'licenses' not in data:
            data['licenses'] = []
        
        # Save back
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f" Fixed {ann_file}")
    
    return True

if __name__ == '__main__':
    print("="*60)
    print("EMERGENCY FIX - Adding missing COCO fields")
    print("="*60 + "\n")
    
    if fix_coco_annotations():
        print("\n FIX APPLIED SUCCESSFULLY!")
        print("\nYou can now resume training. The script will continue from where it left off.")
    else:
        print("\n❌ FIX FAILED!")
        print("Please check your file paths.")