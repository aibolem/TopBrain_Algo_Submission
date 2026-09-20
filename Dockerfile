# Dockerfile for TopBrain multiclass segmentation.

# Edit the base image here, e.g. to use
# FROM --platform=linux/amd64 pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime AS example_algorithm_amd64
# Or list your pip packages in requirements.txt and install them
FROM python:3.10-slim

# Note on image selection:
#   - cuda12.6 is required for the T4 GPU instances used on Grand Challenge
#   - The 'runtime' image is sufficient for inference; 'devel' is only needed if you
#     compile custom CUDA kernels

# Ensures that Python output to stdout/stderr is not buffered: prevents missing information when terminating
ENV PYTHONUNBUFFERED=1

# Create the user
RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user

WORKDIR /opt/app

# Create a virtualenv that inherits the system-site-packages (i.e. torch, cuda libs)
# This avoids PEP 668 externally-managed-environment errors on newer PyTorch images
# --without-pip is needed because the base image does not ship ensurepip;
# pip is inherited from system-site-packages instead.
RUN python -m venv --system-site-packages --without-pip /home/user/venv
# "Activate" the venv for all subsequent RUN, CMD, and ENTRYPOINT instructions.
# Each RUN is a fresh shell so source-based activation doesn't persist between layers.
ENV PATH="/home/user/venv/bin:$PATH"

COPY --chown=user:user requirements.txt /opt/app/
# TODO: Uncomment the following line if you are using any resources (e.g. model weights)
# COPY --chown=user:user resources /opt/app/resources

# You can add any Python dependencies to requirements.txt
# NOTE: should drop --user in pip install here
RUN python -m pip install \
    --no-cache-dir \
    --no-color \
    --requirement /opt/app/requirements.txt

# All required files are copied to the Docker container
COPY --chown=user:user inference.py /opt/app/
COPY --chown=user:user main.py /opt/app/
COPY --chown=user:user torch_utilities.py /opt/app/

# debug
# List the directory tree and print environment variables
# and log python version
RUN echo "Current directory contents:" && \
    ls -laR /opt/app && \
    echo "Python version:" && \
    python --version && \
    echo "env:" && \
    env

# Verify Python and installed packages
RUN which python && \
    python -c "import sys; print('Python:', sys.executable)" && \
    python -m pip --version && \
    python -m pip list

ENTRYPOINT ["python", "main.py"]
