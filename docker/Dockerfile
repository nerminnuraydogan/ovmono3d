ARG PYTORCH="2.7.1"
ARG CUDA="12.8"
ARG CUDNN="9"

FROM pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn${CUDNN}-devel

ENV TORCH_CUDA_ARCH_LIST="12.0"
ENV TORCH_NVCC_FLAGS="-Xfatbin -compress-all"

RUN apt-get update && apt-get install -y git ninja-build libglib2.0-0 libsm6 libxrender-dev libgl1-mesa-dev wget tar unzip ffmpeg \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN conda clean --all

RUN pip install -U iopath
RUN pip install torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

RUN git clone -b main https://github.com/UVA-Computer-Vision-Lab/ovmono3d.git /ovmono3d
WORKDIR /ovmono3d

RUN FORCE_CUDA=1 pip install git+https://github.com/facebookresearch/pytorch3d.git@055ab3a
RUN pip install git+https://github.com/yaojin17/detectron2.git

RUN pip install cython opencv-python scipy pandas einops open_clip_torch open3d

RUN pip install git+https://github.com/apple/ml-depth-pro.git@b2cd0d5
RUN pip install git+https://github.com/facebookresearch/segment-anything.git@dca509f

RUN git clone https://github.com/IDEA-Research/GroundingDINO.git /tmp/GroundingDINO && \
    cd /tmp/GroundingDINO && git checkout 856dde2 && \
    find groundingdino -name "*.cu" -exec sed -i \
      's/AT_DISPATCH_FLOATING_TYPES(\([a-z_]*\)\.type()/AT_DISPATCH_FLOATING_TYPES(\1.scalar_type()/g' {} + && \
    pip install --no-build-isolation . && \
    cd / && rm -rf /tmp/GroundingDINO

RUN pip install transformers==4.41.2

# RUN mkdir -p checkpoints && \
#     wget -P ./checkpoints https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth && \
#     wget -P ./checkpoints https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt && \
#     wget -P ./checkpoints https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth && \
#     wget -P ./checkpoints https://huggingface.co/uva-cv-lab/ovmono3d_lift/resolve/main/ovmono3d_lift.pth


# docker build -t ovmono3d .
# docker run -it --rm --network host --gpus all ovmono3d