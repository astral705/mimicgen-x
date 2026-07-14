# MimicGen-X 合并方案

## 结论

推荐新仓库名：`mimicgen-x`。

原因：新项目本质上仍以 MimicGen 的 task / datagen / robomimic HDF5 格式为核心，但目标明确扩展为 cross-embodiment 和 cross-view 数据生成。仓库名保留来源语义，避免引入过泛的名字。Python 包名第一阶段建议继续保留 `mimicgen`，减少上游脚本、数据集 `env_args`、环境注册和已有用户代码的破坏；等功能稳定后再决定是否迁移到 `mimicgen_x`。

推荐合并方式：不要做机械 Git merge。以 `Hwangye/mimicgen@cross-embodiment` 为 MimicGen 基底，选择性移植 `Ericonaldo/cpgen@tst` 中的 multi-view 渲染能力。`cpgen/tst` 的大部分仓库是 CPGen 研究管线、NeRF、运动规划、真实机器人和训练/评估工具，不应第一阶段整体合入，否则会引入大量重依赖和维护面。

## 已阅读来源

- 本地说明：`/Users/Eric/Project/datagen/AGENT.md`
- cross-embodiment：`https://github.com/Hwangye/mimicgen/tree/cross-embodiment`
  - inspected commit: `7e319f8c5460f0f29d1e900ad73281dd0fa23bb0`
  - base upstream MimicGen commit: `72bd767c255545f462e7ccfb2731f2e5d4c1d9bb`
- cross-view：`https://github.com/Ericonaldo/cpgen/tree/tst`
  - inspected commit: `2d229c7e1d1dc29b9f637afc74654bd637902885`
  - compared with `Ericonaldo/cpgen@main`: `3f3506cc67d56ad54e215ad64b3877090b0239ba`
- style reference：`/Users/Eric/Project/dreamer4-pytorch`

临时阅读目录：`/tmp/datagen-merge-review`。

## 目标

1. 新仓库同时支持：
   - cross-embodiment：Panda source demo 到 Sawyer / UR5e / IIWA 等目标机器人，保持源 demo 配对和物体初始位姿。
   - cross-view：对生成后的 robomimic / MimicGen HDF5 states 做多相机观测渲染，保存相机参数和 TCP 投影信息。
2. 保持最小、清晰、易读的代码组织；避免把 CPGen 的完整研究管线、NeRF、Drake、CuRoBo、wandb、真实机器人文件作为核心依赖。
3. 默认行为尽量保持 upstream MimicGen 兼容；新增能力通过显式配置启用，不再依赖散落的 `MG_*` 环境变量和硬编码路径。
4. 全部重构后的仿真、生成、验证和渲染统一以 `robosuite==1.5.2` 为唯一目标版本；不支持 robosuite 1.4.x。
5. 在你批准前不初始化新仓库、不开始合并、不提交。

## 非目标

- 第一阶段不整体迁移 `demo_aug/`、motion planners、NeRF / Gaussian Splat、policy eval、real-world hardware 脚本。
- 第一阶段不保证完整复现 CPGen 论文的 constraint-preserving 轨迹增强；只移植 `tst` 分支实际新增的 multi-view 渲染能力。
- 第一阶段不重命名 MimicGen 主包，避免大范围 import churn。

## 推荐目标结构

```text
mimicgen-x/
  pyproject.toml
  README.md
  LICENSE
  THIRD_PARTY_NOTICES.md
  mimicgen/
    configs/
    datagen/
    env_interfaces/
    envs/
    models/
    render/
      camera_config.py
      multiview.py
      render_dataset_views.py
      tcp.py
    utils/
      robosuite_1_5.py
      xml_utils.py
  scripts/
    generate_dataset.py
    prepare_src_dataset.py
    verify_demos.py
    orchestrate_paired.py
    render_dataset_views.py
  tests/
    test_camera_xml.py
    test_tcp_projection.py
    test_config_defaults.py
```

Notes:

- `mimicgen/render/` 放 cross-view 逻辑，避免引入 `demo_aug` 命名和 CPGen 大量无关模块。
- `mimicgen/utils/robosuite_1_5.py` 集中封装项目实际需要的 robosuite 1.5.2 控制器访问、controller config 转换和 EEF-site 查询；它不是跨版本兼容层。
- 顶层 `scripts/` 只保留稳定入口；旧的 `mimicgen/scripts/` 可先保留兼容，但新增命令应更清楚。

## 代码合并策略

### 1. Base 选择

以 `Hwangye/mimicgen@cross-embodiment` 的 MimicGen tree 为起点，而不是以 CPGen 为起点。

理由：

- cross-embodiment 分支相对 upstream MimicGen 改动很小且集中：`data_generator.py`、`generate_dataset.py`、`env_interfaces`、`waypoint.py`、`verify_demos.py`、`orchestrate_paired.py`。
- CPGen 仓库结构是独立研究项目，依赖和目标更宽；直接合入会让新仓库失去 minimal 特性。

### 2. Refactor cross-embodiment 改动

保留行为，但改成显式配置：

- `MG_FIX_PLACEMENT` -> `experiment.paired.enabled`
- hardcoded `square_nut` / `SquareNut_joint0` -> `experiment.paired.object_name` 和 `experiment.paired.joint_name`
- `_force_nut_poses` -> 更通用的 `paired_source_placements`
- `MG_GRIP_FORCE_SCALE` / `MG_GRIP_FRICTION_SCALE` / `MG_GRIP_TORSION_SCALE` -> `experiment.physics.gripper_force_scale` / `gripper_friction_scale` / `gripper_torsion_scale`
- `MG_ABS_ACTION` -> `experiment.source.action_mode = "absolute" | "delta"`
- `/data/yrhuang/...` 和 `MG_ROOT` 等路径 -> CLI 参数或 config 字段

需要保留的 cross-embodiment 逻辑：

- 第 k 次生成强制使用第 k 条 source demo 的物体初始位姿。
- 第 k 次生成强制选择第 k 条 source demo，不走 nearest-neighbor selection。
- open-loop replay verification gate。
- gripper physics scaling，并将实际参数写入生成数据 attrs，避免 replay 时遗失物理前提。
- `waypoint.py` 的 `gripper` 未定义 bugfix。
- 所有 controller、EEF site 和环境访问均直接适配 robosuite 1.5.2 API；移植的 1.4.x 调用必须在合入时替换。

### 3. 移植 cross-view 的最小集合

从 `cpgen/tst` 移植：

- `demo_aug/configs/multi_view_config.py` -> `mimicgen/render/camera_config.py`
- `demo_aug/envs/wrapper/multi_view_wrapper.py` -> `mimicgen/render/multiview.py`
- `scripts/dataset_states_to_obs.py` 中 multi-view、camera_info、TCP projection、per-trajectory resampling、`--require-tcp` 相关逻辑 -> `mimicgen/render/render_dataset_views.py`
- `demo_aug/utils/robosuite_utils.py` 中需要的 robosuite 调用 -> `mimicgen/utils/robosuite_1_5.py`
- `demo_aug/utils/mujoco_utils.py::add_camera_to_xml` 的 FOV 修复 -> `mimicgen/utils/xml_utils.py`
- `tests/utils/test_add_camera_to_xml.py` -> `tests/test_camera_xml.py`

暂不移植：

- `demo_aug/generate.py` 的完整 CPGen 轨迹增强入口
- `demo_aug/envs/motion_planners/`
- `demo_aug/objects/`
- `demo_aug/models/` 大量机器人 / NeRF / mesh 资产
- wandb / openai / nerfstudio / drake / curobo 默认依赖
- policy eval、real_world、figure、results 脚本

### 4. 新的流水线

```text
source hdf5
  -> prepare_src_dataset.py
  -> generate_dataset.py --paired config.json
  -> verify_demos.py
  -> render_dataset_views.py --enable-multiview
  -> final hdf5 with states/actions/obs/camera_info/tcp_* metadata
```

cross-view 应作为 post-processing，而不是绑进物理轨迹生成主循环。这样同一批 states 可以用不同 camera preset 重渲染，成本和调试风险都更低。

## 依赖策略

新仓库只维护一个仿真环境。`pyproject.toml` 必须将 `robosuite==1.5.2` 声明为核心运行依赖，禁止使用范围约束、Git commit 或可选 extra 来替代该 pin。经环境验证，项目统一使用 `mujoco==3.3.7` 和 `numpy==1.26.4`，避免 MuJoCo 3.10 API 回归及其与 robosuite 1.5.2 的 Mink / Numba 依赖冲突；不再固定或测试 MuJoCo 2.3.2。

- 核心依赖：`robosuite==1.5.2`、`mujoco==3.3.7`、`numpy==1.26.4`、`h5py`、`tqdm`、`imageio`、`imageio-ffmpeg`、`scipy`、`lxml`、`tyro`。
- `robomimic` 选择一个经 robosuite 1.5.2 端到端验证的版本后精确固定；不能沿用两个来源仓库中任一未验证的 commit。
- 所有安装说明、CI、示例命令和测试环境使用同一份锁定依赖；不提供 `legacy` / `modern` 环境。
- 不把 `drake`、`curobo`、`nerfstudio`、`wandb`、`openai` 放进默认安装。

## 验证计划

不依赖重仿真环境的快速验证：

- `python -m compileall mimicgen scripts`
- `python -c 'import robosuite; assert robosuite.__version__ == "1.5.2"'`
- CLI smoke:
  - `python scripts/generate_dataset.py --help`
  - `python scripts/render_dataset_views.py --help`
  - `python scripts/verify_demos.py --help`
- 单元测试：
  - XML 添加相机时写入 `fovy`
  - camera preset 生成相机名和数量稳定
  - TCP projection 在出画/相机后方时仍返回固定 shape 和 `tcp_in_frame=0`
  - config 默认时 MimicGen 行为不启用 paired / physics override

需要本地 robosuite 1.5.2 环境和数据集的验证：

- 跑 1 条 Square / NutAssembly source demo 的 paired generation，确认 `src_demo_labels` 和 source index 对齐。
- 对生成结果跑 `verify_demos.py --mode abs --gate 1`。
- 对同一个 HDF5 跑 `render_dataset_views.py --enable-multiview --multi-view-preset wide --num-third-views 2 --n 1`。
- 检查输出 HDF5：
  - `obs/agentview_image`
  - `obs/third_view_0_image`
  - `attrs["camera_info"]`
  - `obs/<camera>_tcp_in_frame`
  - `actions_abs` 如源文件存在则保留。

## 风险和待批准决策

1. 许可证：MimicGen 是 NVIDIA Source Code License，带非商业用途限制；CPGen 本体是 MIT。新仓库需要保留 NVIDIA license，并加 `THIRD_PARTY_NOTICES.md` 标明 CPGen 代码片段来源。
2. 包名：建议第一阶段 repo 叫 `mimicgen-x`，Python import 仍叫 `mimicgen`。如果你要求包名也改成 `mimicgen_x`，工作量和破坏面会明显变大。
3. full CPGen：建议暂不合入完整 `demo_aug` 研究管线。如果你确认新仓库必须包含 CPGen 的 constraint-preserving 轨迹增强，而不只是 cross-view 渲染，需要单独做第二阶段方案。
4. 版本基线：以 `robosuite==1.5.2` 为唯一支持目标。相对 Hwangye 原始 1.4.x 环境的数值差异，需在 1.5.2 基线下记录和验收，而不是通过保留 legacy 环境规避。
5. 任务泛化：当前 cross-embodiment patch 对 SquareNut 有硬编码。合并时建议先泛化成 config，但第一条端到端测试仍以 Square / NutAssembly 为主。

## 执行步骤（待批准后）

1. 在 `/Users/Eric/Project/datagen` 初始化新 repo，保留 `AGENT.md`。
2. 导入 MimicGen base 和 cross-embodiment patch，先保持功能等价。
3. 重构 paired / physics / abs-action 配置，移除硬编码环境变量路径。
4. 移植 minimal multi-view render 模块和脚本。
5. 增加 pyproject、README、license notices、基础 tests。
6. 在 `robosuite==1.5.2` 环境跑轻量验证；如本机环境可用，再跑 1-demo 仿真验证和 multi-view 渲染验证。
7. 生成变更摘要，等待你 review；未经批准不 commit。
