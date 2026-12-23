# AutoKernel B200 4P+4D 镜像

适用于 Linux amd64 和单机 8 张 B200。预构建镜像的版本标签为 `ccab93a`，保留了原项目的 LICENSE、NOTICE、推理引擎和压测程序。模型、数据集、主机驱动和独立的官方对照环境需另备。默认进入 Bash。

## 从腾讯云拉取

```bash
image=autokernel-opensource.tencentcloudcr.com/deepinfer-opensource/autokernel-deepseek-v4.1-flash-b200-4p4d:ccab93a
docker pull "$image"
./images/b200/verify.sh "$image"
```

从仓库根目录执行以上命令。验证脚本会加载编译好的扩展，运行 13 项 CPU 测试，并检查离线压测计划。

## 载入离线镜像

将发布目录中的镜像文件和同名校验文件放在一起。在装有 Docker 和 Zstandard 的 Linux 主机执行以下命令。

```bash
archive=autokernel-deepseek-v4.1-flash-b200-4p4d-ccab93a-linux-amd64.tar.zst
sha256sum -c "$archive.sha256"
zstd -dc "$archive" | docker image load
image=autokernel-deepseek-v4.1-flash-b200-4p4d:ccab93a
docker image inspect "$image" --format '{{.Id}} {{.Os}}/{{.Architecture}}'
```

载入后可用 `image-id.txt` 核对镜像 ID，再回到仓库根目录执行 `./images/b200/verify.sh "$image"`。

## 在目标机器上验收

沿用拉取或载入时设置的 `image` 变量，检查容器能否访问 8 张 B200。将 `MODEL_DIR` 换成模型配置和分词器所在的目录，执行合成权重测试。

```bash
docker run --rm --gpus all "$image" nvidia-smi -L
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 IMAGE_TAG="$image" \
  docker compose -f b200/docker/docker-compose.yml run --rm --pull never autokernel-4p4d \
  python benchmarks/run_b200_bench.py --system 4p4d --mode offline \
  --concurrency 16 --limit-requests 32 --output-tokens 16 --dummy
```

权重、数据集和对照组的设置见 [B200 压测说明](../../b200/README.md#quick-start)。

## 用源码重新构建

使用有 Docker Buildx 的 Linux amd64 主机，准备 Git 和 Python 3.11 以上版本。首次构建需能访问 NVIDIA、Ubuntu、PyPI、PyTorch 和 GitHub。请用具备本机 Docker 访问权限的账户执行。以下命令从仓库根目录开始，第二个路径是可复用的构建缓存，请放在源码目录外。重建脚本支持 Git 克隆和解压后的源码包。需要编译当前工作树时，请在根目录执行 `./images/build.sh b200`。

```bash
cd images/b200
./rebuild.sh ../../b200 "$HOME/ak-b200/payload"
./export.sh "$HOME/ak-b200/release"
```

- `prepare.py` 按 `vendors` 固定算子提交，并按 `SHA256SUMS` 检查 Python 安装包。`rebuild.sh` 按 `source.sums` 提取并校验 B200 源码。
- 可用 `WHEEL_INDEX` 选择 HTTPS Python Simple 索引，`UBUNTU_MIRROR` 选择 Ubuntu 软件源。两者均不需要写入个人凭据。`CACHE_ONLY=1` 在准备依赖时只校验已有文件，基础镜像和系统工具链仍需本地缓存或网络。
- 默认 `MAX_JOBS=4`、`NVCC_THREADS=2`。若主机内存不足，可将两者降至 2 和 1。CUDA 工具包和 Python wheel 版本已锁定，Ubuntu 系统包和部分编译时间戳会随构建时间变化。
- 分阶段构建沿用上游算子及编译开关，保留 CUDA 编译器以支持运行时 JIT。NVLink 扩展直接安装到 Python 包，首次启动无需再次为该扩展调用编译器。
- 上游使用 NCCL 2.32.3 覆盖 PyTorch 元数据要求的 2.29.7。运行 `pip check` 时会提示此冲突。请结合 `verify.sh` 输出的实际加载版本判断，并在目标机器验证通信。
- `export.sh` 会先验证镜像，再写入压缩包、重载检查镜像 ID、生成 SHA-256 和依赖清单。脚本不会推送镜像。
