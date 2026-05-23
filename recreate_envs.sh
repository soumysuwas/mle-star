#!/bin/bash

# ==============================================================================
# Conda Environment Recreation Script
# ==============================================================================
#
# This script provides instructions and commands on how to recreate the exported
# Conda environments.
#
# There are two types of YAML files provided for each environment:
# 
# 1. <env_name>.yml
#    This file contains the exact packages, versions, and build strings of the 
#    original environment. It is best used for exact reproducibility on the 
#    same OS and platform.
#
# 2. <env_name>_from-history.yml
#    This file contains only the packages that were explicitly installed using 
#    `conda install`. It is best used when moving across different operating 
#    systems (e.g., Linux to Windows) to allow Conda to resolve the best 
#    dependencies for the new platform.
#
# ==============================================================================

# Directory where the YAML files are stored
ENV_DIR="/raid/ai24mtech14001/projects/Conda Environments"

# Example 1: Recreating an environment exactly as it was
# Uncomment and run the command below to recreate the 'acs' environment exactly
# conda env create -f "$ENV_DIR/acs.yml"

# Example 2: Recreating an environment from history (cross-platform friendly)
# Uncomment and run the command below to recreate the 'acs' environment from history
# conda env create -f "$ENV_DIR/acs_from-history.yml"

# Note: If an environment with the same name already exists, you can either:
# a) Remove it first:
#    conda env remove -n <env_name>
# b) Or update the existing one:
#    conda env update -f "$ENV_DIR/<file_name>.yml" --prune

echo "To recreate an environment, use one of the following commands:"
echo "  conda env create -f \"$ENV_DIR/<env_name>.yml\""
echo "  conda env create -f \"$ENV_DIR/<env_name>_from-history.yml\""
