import torch
import sys

def inspect_checkpoint(checkpoint_path):
    print(f"Inspecting checkpoint: {checkpoint_path}")
    try:
        # Load the checkpoint on CPU to avoid CUDA errors if not available
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if isinstance(checkpoint, dict):
            print("Checkpoint is a dictionary with keys:")
            print(checkpoint.keys())
            
            # Check for specific interesting keys
            if 'epoch' in checkpoint:
                print(f"Epoch: {checkpoint['epoch']}")
            
            if 'args' in checkpoint:
                print("Args found in checkpoint:")
                print(checkpoint['args'])
                
            if 'config' in checkpoint:
                print("Config found in checkpoint:")
                print(checkpoint['config'])
                
            if 'state_dict' in checkpoint:
                 print("Contains 'state_dict'.")
            else:
                 # It might be the state_dict itself
                 print("Does not contain 'state_dict' key. Checking if it is a state_dict itself...")
                 first_key = next(iter(checkpoint))
                 print(f"First key: {first_key}")
                 if 'weight' in first_key or 'bias' in first_key:
                     print("Looks like a state_dict.")
        else:
            print("Checkpoint is not a dictionary.")
            print(type(checkpoint))

    except Exception as e:
        print(f"Error loading checkpoint: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = "checkpoints/small.pt"
    
    inspect_checkpoint(path)
