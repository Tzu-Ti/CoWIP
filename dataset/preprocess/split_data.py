import glob, os
import json
import random
import argparse

def parser():
    parser = argparse.ArgumentParser(description="Parser for CSI dataset preprocessing")
    # data path
    parser.add_argument("--dataset_root", required=True, help="Path to the root directory of the CSI dataset")
    parser.add_argument("--glob_path", required=True, help="Glob path to find the CSI files")
    # number of validation
    parser.add_argument("--split", action='store_true', help="Whether to split the dataset into train and validation sets")
    parser.add_argument("--val_number", type=int, help="Number of files to use for validation")
    # save name
    parser.add_argument("--save_name", type=str)
    return parser.parse_args()

args = parser()
if args.split:
    csi_files = glob.glob(os.path.join(args.dataset_root, args.glob_path, "*.npz"))
    print(f"Found {len(csi_files)} CSI files")
    random.shuffle(csi_files)
    train = csi_files[:-args.val_number]
    val = csi_files[-args.val_number:]

    data = {
        "train": train,
        "val": val
    }

    with open(f"{args.save_name}.json", 'w') as json_file:
        json.dump(data, json_file)
else:
    csi_files = glob.glob(os.path.join(args.dataset_root, args.glob_path, "*.npz"))
    print(f"Found {len(csi_files)} CSI files")
    data = {
        args.save_name: csi_files
    }
    with open(f"{args.save_name}.json", 'w') as json_file:
        json.dump(data, json_file)
