"""
Convert ONNX model to TensorRT Engine
Run this script on the Jetson Orin AGX

Requirements on Jetson:
- JetPack 5.x or 6.x
- TensorRT 8.x+
- Python 3.8+
"""

import tensorrt as trt
import argparse
from pathlib import Path
import time


class TensorRTConverter:
    """Convert ONNX model to TensorRT engine"""
    
    def __init__(self, onnx_path, engine_path, precision='fp16', max_batch_size=1):
        self.onnx_path = onnx_path
        self.engine_path = engine_path
        self.precision = precision
        self.max_batch_size = max_batch_size
        
        # TensorRT logger
        self.logger = trt.Logger(trt.Logger.INFO)
    
    def build_engine(self):
        """Build TensorRT engine from ONNX model"""
        
        print("\n" + "="*60)
        print("TensorRT Engine Builder")
        print("="*60)
        print(f"\nONNX Model: {self.onnx_path}")
        print(f"Output Engine: {self.engine_path}")
        print(f"Precision: {self.precision}")
        print(f"Max Batch Size: {self.max_batch_size}")
        
        # Create builder
        builder = trt.Builder(self.logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, self.logger)
        
        # Parse ONNX model
        print("\nParsing ONNX model...")
        with open(self.onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                print("ERROR: Failed to parse ONNX model!")
                for error in range(parser.num_errors):
                    print(parser.get_error(error))
                return None
        
        print("    ONNX model parsed successfully")
        
        # Create builder config
        config = builder.create_builder_config()
        
        # Set memory pool limit (adjust based on available memory)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB
        
        # Enable FP16 precision if requested
        if self.precision == 'fp16' and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("    FP16 precision enabled")
        
        # Enable INT8 precision if requested
        elif self.precision == 'int8' and builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            print("    INT8 precision enabled")
            print("Note: INT8 requires calibration data for best accuracy")
        
        # Build engine
        print("\nBuilding TensorRT engine...")
        print("This may take several minutes...")
        
        start_time = time.time()
        serialized_engine = builder.build_serialized_network(network, config)
        build_time = time.time() - start_time
        
        if serialized_engine is None:
            print("ERROR: Failed to build engine!")
            return None
        
        print(f"    Engine built in {build_time:.2f} seconds")
        
        # Save engine
        print(f"\nSaving engine to {self.engine_path}...")
        with open(self.engine_path, 'wb') as f:
            f.write(serialized_engine)
        
        print(f"    Engine saved successfully")
        
        # Get engine size
        engine_size_mb = Path(self.engine_path).stat().st_size / (1024 * 1024)
        print(f"\nEngine size: {engine_size_mb:.2f} MB")
        
        return serialized_engine
    
    def print_engine_info(self):
        """Print information about the built engine"""
        
        if not Path(self.engine_path).exists():
            print("Engine file not found!")
            return
        
        print("\n" + "="*60)
        print("Engine Information")
        print("="*60)
        
        # Load engine
        runtime = trt.Runtime(self.logger)
        with open(self.engine_path, 'rb') as f:
            engine = runtime.deserialize_cuda_engine(f.read())
        
        # Print bindings info
        print(f"\nNumber of bindings: {engine.num_bindings}")
        
        for i in range(engine.num_bindings):
            binding_name = engine.get_binding_name(i)
            binding_shape = engine.get_binding_shape(i)
            binding_dtype = engine.get_binding_dtype(i)
            is_input = engine.binding_is_input(i)
            
            print(f"\nBinding {i}:")
            print(f"  Name: {binding_name}")
            print(f"  Shape: {binding_shape}")
            print(f"  Type: {binding_dtype}")
            print(f"  Input: {is_input}")


def main(args):
    """Main conversion function"""
    
    # Verify ONNX file exists
    if not Path(args.onnx).exists():
        print(f"ERROR: ONNX file not found: {args.onnx}")
        return
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create converter
    converter = TensorRTConverter(
        onnx_path=args.onnx,
        engine_path=args.output,
        precision=args.precision,
        max_batch_size=args.batch_size
    )
    
    # Build engine
    engine = converter.build_engine()
    
    if engine is not None:
        # Print engine info
        converter.print_engine_info()
        
        print("\n" + "="*60)
        print("Conversion Complete!")
        print("="*60)
        print(f"\n    TensorRT engine ready: {args.output}")
        print("\nYou can now run inference using the real-time inference script")
    else:
        print("\n Conversion failed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Convert ONNX model to TensorRT engine'
    )
    
    parser.add_argument('--onnx', required=True,
                       help='path to ONNX model')
    parser.add_argument('--output', default='models/maskrcnn.trt',
                       help='output TensorRT engine path')
    parser.add_argument('--precision', default='fp16',
                       choices=['fp32', 'fp16', 'int8'],
                       help='precision mode')
    parser.add_argument('--batch-size', default=1, type=int,
                       help='maximum batch size')
    
    args = parser.parse_args()
    main(args)