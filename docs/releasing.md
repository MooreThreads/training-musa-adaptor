# 构建与发布验收

[文档导航](README.md) · [贡献指南](../CONTRIBUTING.md) · [测试与验证](testing.md)

发布的是一组有明确契约与验证边界的运行时适配。文档结构完整不代表所有框架、版本、
设备和训练模式都已验收。发行版本与上游框架及 TrainingSuite 都独立，以 `pyproject.toml`
为准；版本变更规则和 suite 映射见
[版本契约核查](versioning.md#本包版本与-trainingsuite-的对应关系)，
开发版本标识只有在真实发布流程中才变更。

## 从干净源码构建

目录搬迁或模块删除后，旧 `build/lib` 可能残留文件，增量 wheel 会把它们一起打包。
发布构建使用隔离的源码快照，不复用开发目录中的 build、egg-info 或 dist。
对准备发布的已提交版本，可在仓库根目录执行：

```bash
release_root="$(mktemp -d)"
git archive HEAD | tar -x -C "$release_root"
python3 -m pip wheel --no-deps --no-build-isolation --no-cache-dir \
  --wheel-dir "$release_root/dist" "$release_root"
```

该命令只包含 HEAD 中已提交的文件。核验未提交改动时，另建临时源码副本，明确复制
`src/training_musa_adaptor`、`pyproject.toml`、README、LICENSE 和 NOTICE，排除缓存与构建产物。
构建工具需预先可用；本库的安装和构建不应升级厂商运行栈。

## 检查产物与入口

1. 比较 wheel 内文件与源码：应包含 `_engine/`、`patches/torch/`、`py.typed` 和发行元数据，
   不应同时包含已删除的 `_engine.py`、`_config.py` 或旧 Torch 模块。
2. 检查 `torch.backends` entry point 和诊断 CLI entry point。
3. 在临时环境安装 wheel，在仓库外的新进程打印 `training_musa_adaptor.__file__`，确认没有
   导入 editable checkout；检查全部声明、suite 和公开 API。
4. 验证仅 import 本包无副作用，显式 install / uninstall 可用；在具备 torch 的环境验证
   真实 `import torch` 自动入口、白名单自动侦测、AUTOLOAD 的 0/1 覆盖以及 ENABLED 总开关。
5. 运行与变更相关的测试、静态检查和文档检查，记录失败、跳过及未执行的硬件范围。

TLS 修复还要求 wheel 包含 `_native/tls_owned.cpp`，且不包含临时编译的 `.so`、
对象文件或 Ninja 缓存。用隔离安装的 wheel 在已审 vendor 栈验证首次主机编译和
缓存加载；只有源码文件存在不能代替原生引用所有权/GC 验收。

不要将系统环境已有安装的通过结果误当作 wheel 验证。entry point 是否存在由发行元数据决定，
只在源码上设置 PYTHONPATH 不能覆盖这一项。

发布流程还必须更新[版本契约核查](versioning.md#本包版本与-trainingsuite-的对应关系)中的
TrainingSuite ↔ adaptor 映射表，并用发版镜像清单核对记录的栈版本。`pyproject.toml` 版本
按本包自身变更规则递增，不因 TrainingSuite 发版自动同号。

## 交付说明

说明用户可见行为、保留或改变的配置契约、版本核查、实际测试和限制。
补丁 ID、suite 选择与应用顺序属于兼容契约；私有源码路径调整也应提示维护脚本的迁移位置。
当前布局详见[架构](design.md)，逐项验证范围只维护在[台账](PATCH_LEDGER.md)。
