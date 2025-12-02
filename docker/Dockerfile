FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel

ENV NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-all}
ENV NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:+$NVIDIA_DRIVER_CAPABILITIES,}graphics
ENV LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64/

SHELL ["/bin/bash", "-c"]

EXPOSE 6006 6007 6008

# Create group and user
ARG USER_ID=1000
ARG GROUP_ID=1000
RUN if ! getent group docker_group >/dev/null; then \
        addgroup --gid $GROUP_ID docker_group; \
    fi
RUN if ! id -u docker_user >/dev/null 2>&1; then \
        adduser --disabled-password --gecos '' --uid $USER_ID --gid $GROUP_ID --home /home/docker_user docker_user; \
    fi

# Set working directory as root
WORKDIR /home/docker_user

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y graphviz libgraphviz-dev \
        vim \
        gosu \
        g++ \
        gedit \
        curl \
        unzip \
        git \
        wget \
        python3-pip \
        python3-testresources \
        libcanberra-gtk-module \
        libcanberra-gtk3-module && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements.txt / 
RUN pip3 install -r /requirements.txt
RUN ln -s /usr/bin/python3 /usr/bin/python
RUN pip install --no-cache-dir torch transformers pillow tqdm pandas huggingface-hub
RUN pip install opencv-python
RUN pip install scikit-learn
RUN pip install matplotlib


# Finally switch to non-root user
USER docker_user
WORKDIR /home/docker_user
