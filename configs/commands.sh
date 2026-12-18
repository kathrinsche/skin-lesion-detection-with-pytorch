#!/bin/bash

# Example file for a batch script to be encrypted

# System specific steps excluded from this script (need to added depending on the target system):
# Load keys to access encrypted input data container, output data container and application container

# Mount data containers at secure node

# Execute application container
# The program itself will run within the Singularity image. You need to point
# the program to the input and output folders and add the program-specific
# arguments. Both can be incorporated via arguments or configuration files.
singularity exec --pem-path=/keys/image.key \
  --contain \
  --writable-tmpfs \
  --bind /mnt/input_data:/input:ro \
  --bind /mnt/output_data:/output:rw \
  ~/image.sif \
  python /app/src/train.py --input-dir /input/HAM10000 --output-dir /output --config /app/configs/realistic.yaml





