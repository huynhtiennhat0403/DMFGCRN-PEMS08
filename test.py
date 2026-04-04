"""
Test script to verify DMFGCRN model with NAPL before training
"""
import os
import sys
import torch
import numpy as np
import configparser

file_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(file_dir)

from model.DMFGCRN import DMFGCRN
from lib.TrainInits import print_model_parameters

def test_model():
    """Test DMFGCRN model forward pass with dummy data"""
    
    print("="*60)
    print("DMFGCRN Model Test - NAPL Implementation")
    print("="*60)
    
    # Parse config
    config_file = './config_file/PEMSD8_DMFGCRN.conf'
    config = configparser.ConfigParser()
    config.read(config_file)
    
    # Set up arguments object
    class Args:
        def __init__(self, config):
            # Data
            self.num_nodes = int(config['data']['num_nodes'])
            self.lag = int(config['data']['lag'])
            self.horizon = int(config['data']['horizon'])
            self.steps_per_day = int(config['data']['steps_per_day'])
            self.add_time_in_day = config['data'].getboolean('add_time_in_day')
            self.use_day = config['model'].getboolean('use_day')
            self.use_week = config['model'].getboolean('use_week')
            
            # Model
            self.input_dim = int(config['model']['input_dim'])
            self.output_dim = int(config['model']['output_dim'])
            self.embed_dim = int(config['model']['embed_dim'])
            self.rnn_units = int(config['model']['rnn_units'])
            self.num_layers = int(config['model']['num_layers'])
            self.cheb_k = int(config['model']['cheb_order'])
    
    args = Args(config)
    
    print(f"\n[Config Loaded]")
    print(f"  Nodes: {args.num_nodes}")
    print(f"  Lag: {args.lag}, Horizon: {args.horizon}")
    print(f"  Input Dim: {args.input_dim}, Output Dim: {args.output_dim}")
    print(f"  Embed Dim: {args.embed_dim}, RNN Units: {args.rnn_units}")
    print(f"  Add Time in Day: {args.add_time_in_day}, Use Week: {args.use_week}")
    
    # Create model
    print(f"\n[Creating Model]")
    model = DMFGCRN(args)
    print_model_parameters(model)
    
    # Create dummy input
    # Shape: [B, T, N, C] where C = 1 (traffic) + 1 (time) + 1 (day) = 3
    batch_size = 2
    seq_len = args.lag
    input_channels = 1 + (1 if args.add_time_in_day else 0) + (1 if args.use_week else 0)
    
    print(f"\n[Creating Dummy Data]")
    print(f"  Input shape: [{batch_size}, {seq_len}, {args.num_nodes}, {input_channels}]")
    
    dummy_input = torch.randn(batch_size, seq_len, args.num_nodes, input_channels)
    
    # Test forward pass - Pretrain mode (i=1)
    print(f"\n[Test 1: Pretrain Mode (Single Encoder)]")
    try:
        with torch.no_grad():
            output_pretrain = model(dummy_input, i=1)
        print(f"  ✓ Success!")
        print(f"  Output shape: {output_pretrain.shape}")
        print(f"  Expected shape: [{batch_size}, {args.horizon}, {args.num_nodes}, {args.output_dim}]")
        assert output_pretrain.shape == (batch_size, args.horizon, args.num_nodes, args.output_dim), \
            f"Output shape mismatch!"
    except Exception as e:
        print(f"  ✗ Failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test forward pass - Full mode (i=2) with 3-layer progressive decoupling
    print(f"\n[Test 2: Full Mode (3-Layer Progressive Decoupling)]")
    try:
        with torch.no_grad():
            output_full = model(dummy_input, i=2)
        print(f"  ✓ Success!")
        print(f"  Output shape: {output_full.shape}")
        print(f"  Expected shape: [{batch_size}, {args.horizon}, {args.num_nodes}, {args.output_dim}]")
        assert output_full.shape == (batch_size, args.horizon, args.num_nodes, args.output_dim), \
            f"Output shape mismatch!"
    except Exception as e:
        print(f"  ✗ Failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test backward pass
    print(f"\n[Test 3: Backward Pass (Gradient Computation)]")
    try:
        model.train()
        output = model(dummy_input, i=2)
        loss = output.mean()
        loss.backward()
        print(f"  ✓ Success!")
        print(f"  Loss: {loss.item():.6f}")
        
        # Check if gradients are computed
        total_grad_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_grad_norm += p.grad.data.norm(2).item() ** 2
        total_grad_norm = total_grad_norm ** (1/2)
        print(f"  Total Gradient Norm: {total_grad_norm:.6f}")
        
    except Exception as e:
        print(f"  ✗ Failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test NAPL mechanism
    print(f"\n[Test 4: NAPL (Node Adaptive Parameter Learning)]")
    try:
        # Check if node_feature_encoder exists in DEGL
        from model.DEGL import DEGL
        degl = DEGL(dim_in=1, dim_out=64, cheb_k=2, embed_dim=10)
        
        if hasattr(degl, 'node_feature_encoder'):
            print(f"  ✓ NAPL mechanism detected in DEGL!")
            
            # Test with node features
            # DEGCRN actually calls DEGL like this:
            # - x shape: [B, N, C] (after taking one timestep from [B, T, N, C])
            # - node_embeddings[0] shape: [B, N, embed_dim] (after indexing [:, t, :, :])
            # - node_embeddings[1] shape: [N, embed_dim] (static)
            # - node_features shape: [B, N, 1] (from main forward)
            
            dummy_x = torch.randn(2, 170, 1)  # [B, N, C]
            dummy_node_embeddings = [torch.randn(2, 170, 10), torch.randn(170, 10)]  # One timestep only
            dummy_node_features = torch.randn(2, 170, 1)  # [B, N, 1]
            
            output_with_napl = degl(dummy_x, dummy_node_embeddings, node_features=dummy_node_features)
            print(f"  ✓ DEGL forward with node_features successful!")
            print(f"  Output shape: {output_with_napl.shape}")
            assert output_with_napl.shape == (2, 170, 64), f"Output shape mismatch!"
            
            # Test without node features (backward compatibility)
            output_without_napl = degl(dummy_x, dummy_node_embeddings, node_features=None)
            print(f"  ✓ DEGL forward without node_features (fallback) successful!")
            print(f"  Output shape: {output_without_napl.shape}")
            print(f"  ✓ NAPL backward compatibility verified!")
            
        else:
            print(f"  ✗ NAPL mechanism NOT found in DEGL!")
            return False
            
    except Exception as e:
        print(f"  ✗ Failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    # Summary
    print(f"\n" + "="*60)
    print(f"✓ All tests passed!")
    print(f"="*60)
    print(f"\nModel is ready for training!")
    print(f"Next step: Run `python run.py --dataset PEMSD8 --model DMFGCRN`")
    print(f"="*60 + "\n")
    
    return True


if __name__ == '__main__':
    success = test_model()
    sys.exit(0 if success else 1)
