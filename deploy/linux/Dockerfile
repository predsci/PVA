# Builder image for the PVA Linux AppImage. Not a runtime image -- it
# only ever runs deploy/linux/build.sh inside a throwaway container
# started by deploy-linux.sh (repo bind-mounted read-only at /src,
# output at /out). See deploy/linux/README.md.
#
# BASE_IMAGE is chosen per target arch by the glibc floor of the
# PySide6 wheel (deploy-linux.sh passes it): x86_64 -> ubuntu:22.04
# (glibc 2.35), aarch64 -> ubuntu:24.04 (glibc 2.39).
ARG BASE_IMAGE=ubuntu:22.04
FROM ${BASE_IMAGE}
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl bzip2 xz-utils file git binutils squashfs-tools \
    xvfb desktop-file-utils \
    libgl1 libgl1-mesa-dri libegl1 libopengl0 libglx0 \
    libx11-6 libx11-xcb1 libxext6 libxrender1 libxi6 libxfixes3 libxcursor1 \
    libxrandr2 libxkbcommon0 libxkbcommon-x11-0 \
    libxcb1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
    libxcb-randr0 libxcb-render0 libxcb-render-util0 libxcb-shape0 \
    libxcb-shm0 libxcb-sync1 libxcb-xfixes0 libxcb-xinerama0 libxcb-xkb1 \
    libfontconfig1 libfreetype6 libdbus-1-3 libglib2.0-0 libsm6 libice6 \
  && rm -rf /var/lib/apt/lists/*
# Miniforge (arch from uname -m), then the deploy env -- layer cached on environment.yml
COPY environment.yml /tmp/environment.yml
RUN curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh \
  && bash /tmp/miniforge.sh -b -p /opt/conda && rm /tmp/miniforge.sh \
  && /opt/conda/bin/conda create -y -n pyvisual-apps-deploy python=3.13.9 pyhdf \
  && /opt/conda/bin/conda env update -n pyvisual-apps-deploy -f /tmp/environment.yml \
  && /opt/conda/bin/conda clean -afy
ENV PATH=/opt/conda/envs/pyvisual-apps-deploy/bin:/opt/conda/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 LIBGL_ALWAYS_SOFTWARE=1 QT_QPA_PLATFORM=
# appimagetool (continuous tag; arch-named asset), extracted ahead of time
# rather than run directly: its runtime stub is a static-PIE ELF that an
# emulator refuses to execute outright, so the tool is unsquashfs'd out of
# the AppImage here (needs python3, hence this layer coming after the conda
# one) and invoked through its own AppRun instead of the AppImage file.
# The type2-runtime asset baked in alongside it is handed to appimagetool
# at packaging time (build.sh's --runtime-file), so the AppImages this
# image produces carry the same runtime without ever executing it either.
COPY linux/extract_appimage.sh /usr/local/bin/extract_appimage.sh
RUN chmod +x /usr/local/bin/extract_appimage.sh \
  && curl -fsSL -o /tmp/appimagetool.AppImage https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$(uname -m).AppImage \
  && extract_appimage.sh /tmp/appimagetool.AppImage /opt/appimagetool \
  && rm /tmp/appimagetool.AppImage \
  && ln -s /opt/appimagetool/AppRun /usr/local/bin/appimagetool \
  && curl -fsSL -o /opt/appimagetool/runtime https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-$(uname -m) \
  && chmod +x /opt/appimagetool/runtime
WORKDIR /src
