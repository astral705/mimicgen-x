# TCP 对齐的数学推导

这份文档解释 `mimicgen/env_interfaces/transform.py` 里那个「把 eef 对齐到 TCP」的常量变换：
它到底定义了什么、$\delta_G$ 是怎么算出来的、在生成路径上是怎么合成的、以及为什么某些地方
必须绕回原始 site 系。目标是让人能独立复现这套推导，并在模型侧安全地复用它。

对应代码：

| 文件 | 作用 |
|---|---|
| `mimicgen/env_interfaces/transform.py` | 变换的定义 + 每个 gripper 的常数表 |
| `mimicgen/scripts/measure_gripper_geometry.py` | 测量几何、导出常数、`--verify` 端到端校验 |
| `mimicgen/env_interfaces/robosuite.py` | 变换在 MimicGen ↔ robosuite 边界上的唯一使用点 |
| `mimicgen/scripts/render_dataset_views.py` | 把 TCP 投影进数据集的地方（注意：存的是**未对齐**的点） |
| `mimicgen/scripts/render_tcp_frames.py` | 把这几个点画在 gripper 几何上，供目视核对 |

---

## 0. 符号与三个容易混淆的「末端」

MuJoCo 场景里跟「末端执行器」沾边的其实有三个不同的东西，它们不是同一个点：

| 记号 | 代码取值 | 物理含义 |
|---|---|---|
| $H$ | `sim.data.body_xpos/xmat[robot.robot_model.eef_name["right"]]`（如 `robot0_right_hand`） | 手腕法兰，机械臂 FK 的终点，gripper 装上去的接口 |
| $S$ | `sim.data.site_xpos/xmat[ctrl.ref_name]`，`ctrl.ref_name` 由 `get_eef_site_name(robot)` 给出，通常是 `gripper0_right_grip_site` | **OSC 控制器真正跟踪的参考点**。在 XML 里是 `<body name="eef" pos="0 0 d"><site name="grip_site" pos="0 0 0"/></body>` |
| $X$ | 只存在于 `RobosuiteInterface.get_robot_eef_pose()`，且需 `MG_TCP_ALIGN=1` | 本文要定义的 **TCP frame** |

三点关系：$H \to S$ 是每个 gripper XML 里手填的常量（Panda 的 `eef` body 在 `pos="0 0 0.097"`，
OnRobot RG2 在 `pos="0 0 0.14"`，而且 gripper 根 body 相对法兰还带一个常量 quat）；
$S \to X$ 就是本文的 $T_G$。

> **注意**：数据集里已有的 `<camera>_tcp_pixel` / `<camera>_tcp_in_frame`
> （`mimicgen/scripts/render_dataset_views.py:85`）取的是 `sim.data.site_xpos[site_id]`，
> 也就是**原始 $S$，不含任何 offset**。历史数据集里的 "tcp" 与本文的 TCP frame 不是同一个点。

全文用 4×4 齐次矩阵表示位姿，

$$
S=\begin{pmatrix} R_S & p_S \\ \mathbf 0^\top & 1\end{pmatrix}\in SE(3),
\qquad \hat z=(0,0,1)^\top .
$$

---

## 1. 问题：`grip_site` 本身没有任何几何约束

MimicGen 迁移一条 demo 的方式是「把目标机的 $S$ 放到源机 $S$ 曾经在的位置」。这个做法隐含
假设了「$S$ 相对手指的位置对所有 gripper 一样」——而这个假设是错的。`grip_site` 只是每个
XML 作者手放的一个点，robosuite 没有任何约束它必须在哪。

用 `measure_gripper_geometry.py` 实测（全部在各自 site 系里、张开状态、单位 mm）：

| gripper | `pad_far` $r_G$ | `pad_center` | `jaw_width` |
|---|---:|---:|---:|
| PandaGripper | 4.4 | −3.6 | 79.0 |
| RethinkGripper | 9.9 | −6.6 | 60.1 |
| Robotiq85Gripper | 6.3 | −10.1 | 98.8 |
| CalibratedRobotiq85Gripper | 9.0 | −7.8 | 79.0 |
| Robotiq140Gripper | 2.7 | −30.7 | 125.1 |
| CalibratedRobotiq140Gripper | 7.9 | −26.9 | 72.9 |
| YamGripper | 11.0 | −0.0 | 79.1 |
| RobotiqHandEGripper | 10.0 | −0.0 | 49.4 |
| WSG50Gripper | 16.0 | 0.0 | 110.0 |
| OnRobotRG2Gripper | 17.0 | 0.0 | 100.0 |

`pad_far` 的跨度是 $2.7 \sim 17.0$ mm（约 14 mm），`pad_center` 的跨度是
$-30.7 \sim 0.0$ mm（约 31 mm）。也就是说，同一条 Panda demo 原样重放到
IIWA+Robotiq140 上，物体会落在钳口里一个系统性偏掉一两厘米的位置。

---

## 2. 变换的定义：为什么是**右乘**

定义每个 gripper 一个常量纯平移

$$
T_G=\begin{pmatrix} I_3 & \delta_G\,\hat z \\ \mathbf 0^\top & 1\end{pmatrix},
\qquad \delta_G\in\mathbb R \ \text{（米）}
$$

（代码：`EefTransform.from_approach_offset`，只写 `matrix[2,3] = offset`。）

TCP 位姿定义为

$$
\boxed{\; X_G(t) \;=\; S_G(t)\, T_G \;}
$$

展开：

$$
X_G=\begin{pmatrix} R_S & p_S\\ \mathbf 0^\top & 1\end{pmatrix}
\begin{pmatrix} I & \delta_G \hat z\\ \mathbf 0^\top & 1\end{pmatrix}
=\begin{pmatrix} R_S & p_S + \delta_G R_S\hat z\\ \mathbf 0^\top & 1\end{pmatrix}
$$

于是

$$
R_X = R_S \quad\text{(姿态完全不动)},\qquad
p_X = p_S + \delta_G\,R_S[:,2].
$$

**右乘 vs 左乘**是这里唯一的「数学 trick」，也是最容易写错的地方：

- 右乘 $S\,T$：平移向量写在 **site 自己的局部坐标**里，世界方向 $R_S\hat z$ 随手腕姿态一起转，
  所以永远沿「接近轴」。这才是我们要的——TCP 是固连在手上的一个点。
- 左乘 $T\,S$：平移写在**世界坐标**里，手转了它也不转。那样得到的不是一个固连点，是错的。

因为 $T_G$ 是纯平移，$X$ 和 $S$ 的**旋转分量完全相同**。这意味着所有姿态目标、姿态误差、
姿态 action 都不受这个变换影响——整套改动只动位置。

代码里两个方向：

```python
site_to_eef(S) = S @ T          # 原始 site 位姿 -> MimicGen 用的 TCP 位姿
eef_to_site(X) = X @ T^{-1}     # TCP 位姿 -> 要下发给控制器的 site 位姿
```

---

## 3. $\delta_G$ 的推导

### 3.1 测量量 `pad_far`

先解决坐标轴符号问题。robosuite 不保证 site 的 +z 一定指向手指方向，所以
`measure_gripper_geometry.measure()` 从几何上解出接近轴符号：

$$
s_G=\operatorname{sign}\Big[(p_S-p_H)^\top R_S[:,2]\Big]\in\{-1,+1\}
$$

（$p_H$ 是法兰 body 位置；含义是「从安装点指向 site 的方向」在 site 的 +z 上的投影符号。
当前表里 10 个 gripper 全部为 $+1$。）

然后把两个 fingerpad 的**碰撞 geom 网格顶点**变到 site 系，取沿接近轴最远的那个：

$$
r_G \;=\; \max_{v\in \mathcal V_{\text{pad}}}\; s_G\cdot\big[R_S^\top (v-p_S)\big]_z
$$

$\mathcal V_{\text{pad}}$ 是 `gripper.important_geoms["left_fingerpad"/"right_fingerpad"]`
里所有 geom 的真实顶点云（`_geom_world_vertices`——用真顶点而不是 `geom_xpos`，因为 YAM 手指的
mesh 原点离表面有 0.2 m）。$r_G$ 就是表里的 `pad_far`：**指垫接触面沿接近轴伸出 site 多远**。

测量在**张开饱和态**下进行（连续下发 −1 的 gripper action 100 步）。这不等于 `init_qpos`：
Panda 的 `init_qpos` 恰好是半开，按 qpos 读会得到 41 mm 钳口而不是真实的 87 mm。

### 3.2 对齐条件

把坐标原点沿 site +z 平移 $\delta_G$ 之后，同一个物理点在**新（TCP）系**里的坐标变成
$z' = z - \delta_G$，对应的 reach 变成

$$
r_G' \;=\; s_G\,(z-\delta_G)\Big|_{z=s_G r_G} \;=\; r_G - s_G\,\delta_G .
$$

要求所有 gripper 的 $r_G'$ 相等，取 Panda 作为参考（$r_{\text{ref}} = 4.4$ mm，这样 Panda 自己
的 $\delta=0$，同构生成保持 bit-identical）：

$$
r_G - s_G\delta_G = r_{\text{ref}}
\quad\Longrightarrow\quad
\boxed{\;\delta_G = s_G\,(r_G - r_{\text{ref}})\;}
$$

（$s_G^{-1}=s_G$，所以代码里直接写成 `offset = (pad_far - reference_far) * approach_sign`。）

**物理读法**：$\delta_G>0$ 表示这个爪的指尖比 Panda 伸得更远，于是把 TCP 原点也往前推同样多；
当上层命令「把 TCP 放到某处」时，整只手会相对地后退 $\delta_G$，指尖因此落在同一个地方。

### 3.3 常数表

$$
\delta_G = r_G - 4.4\ \text{mm}
$$

| gripper | $r_G$ (mm) | $\delta_G$ (m) |
|---|---:|---:|
| PandaGripper（参考） | 4.4 | +0.00000 |
| RethinkGripper | 9.9 | +0.00550 |
| Robotiq85Gripper | 6.3 | +0.00187 |
| CalibratedRobotiq85Gripper | 9.0 | +0.00457 |
| Robotiq140Gripper | 2.7 | −0.00166 |
| CalibratedRobotiq140Gripper | 7.9 | +0.00347 |
| YamGripper | 11.0 | +0.00660 |
| RobotiqHandEGripper | 10.0 | +0.00560 |
| WSG50Gripper | 16.0 | +0.01160 |
| OnRobotRG2Gripper | 17.0 | +0.01260 |

重新生成：`python -m mimicgen.scripts.measure_gripper_geometry --json`，把打印的块粘回
`GRIPPER_TCP_OFFSET`。**不要手改**：Robotiq 的 calibrated / native 变体数值不同，因为限制开口
会改变四连杆把指垫停在哪，接触面会移动好几毫米。

---

## 4. 为什么对齐**指尖**而不是**接触点**

一个自然的替代方案是对齐「物体实际被夹住的那个点」。它做不到，因为物体在钳口里的深度
$d$ 是 per-task、per-grasp 的未知量。

指尖对齐能绕开这个未知量。设源 demo 里物体相对源 TCP 系的位姿为

$$
O \;=\; X_{\text{src}}^{-1}\,T_{\text{obj}} .
$$

MimicGen 的迁移就是强制目标机复现同一个 $O$：$X^{*-1}_{\text{tgt}}T'_{\text{obj}} = O$。
由于 TCP 系的定义让**所有 gripper 的张开指尖平面在各自 TCP 系里坐标相同**，
「物体在指尖后方 $d$ 处」这句话在源和目标的 TCP 系里是同一句话——$d$ 是同一个未知量，
在迁移中直接消掉，无论它取什么值。

选**张开态**做基准的原因同理：接近阶段 gripper 一定是张开的，这个状态与任务无关，
而且正是几何真正起作用（碰撞）的阶段。

至于「为什么不干脆改 XML 里 `grip_site` 的位置」：`grip_site` 刚性固连在手掌 link 上，
这正是 OSC 参考点必须具备的性质（四连杆 gripper 的接触几何在闭合过程中会移动好几毫米，
不能当控制参考）。把偏置只放在 datagen 层，也保证了已录制的 action、eef 观测和已训练的策略
全部仍然有效。

---

## 5. 生成路径上的合成

MimicGen 的物体中心变换本身不变：

$$
X^{*}_{\text{tgt}} \;=\; T'_{\text{obj}}\,T_{\text{obj}}^{-1}\,X_{\text{src}}
$$

（$T_{\text{obj}}$ = 源 demo 的物体位姿，$T'_{\text{obj}}$ = 新场景的物体位姿。）

代入 $X_{\text{src}} = S_{\text{src}}T_{\text{src}}$，再换算回控制器需要的 site 位姿
$S^{*}_{\text{tgt}} = X^{*}_{\text{tgt}}T_{\text{tgt}}^{-1}$：

$$
S^{*}_{\text{tgt}}
=\underbrace{T'_{\text{obj}}T_{\text{obj}}^{-1}S_{\text{src}}}_{\text{原来就在做的事}}
\cdot
\underbrace{T_{\text{src}}T_{\text{tgt}}^{-1}}_{\text{新增的全部内容}}
$$

两个纯平移沿同一条局部轴，可交换且可加：

$$
T_{\text{src}}T_{\text{tgt}}^{-1}
=\mathrm{translate}\big((\delta_{\text{src}}-\delta_{\text{tgt}})\,\hat z\big)
$$

所以**整个改动等价于：在目标机自己的工具轴方向上，给整条轨迹加一个常量平移
$(\delta_{\text{src}}-\delta_{\text{tgt}})$**。

三条可以立刻验证的性质：

1. **姿态不变**：$T$ 是纯平移 ⇒ $R(S^{*}_{\text{tgt}})$ 与不开对齐时完全相同。
2. **同构不变**：$\delta_{\text{src}}=\delta_{\text{tgt}}$ ⇒ 该项 $=I$，Panda→Panda 生成
   bit-identical。这也是为什么参考 gripper 必须选 Panda（源 embodiment）。
3. **世界方向随姿态旋转**：平移是右乘的，世界位移是
   $R^{*}_{\text{tgt}}\,(\delta_{\text{src}}-\delta_{\text{tgt}})\hat z$，不是固定世界向量。

---

## 6. 为什么算 action 时必须绕回 site 系

`RobosuiteInterface.target_pose_to_action` 的第一件事是 `eef_to_site(target_pose)`，
然后**在原始 site 系里**和 `_get_raw_eef_pose()` 作差。这不是多此一举。

假设直接在 TCP 系里作差：

$$
p_X^{\text{tgt}}-p_X^{\text{cur}}
=\big(p_S^{\text{tgt}}+\delta R^{\text{tgt}}\hat z\big)-\big(p_S^{\text{cur}}+\delta R^{\text{cur}}\hat z\big)
=\underbrace{\big(p_S^{\text{tgt}}-p_S^{\text{cur}}\big)}_{\text{控制器真正需要的}}
+\underbrace{\delta\,\big(R^{\text{tgt}}-R^{\text{cur}}\big)\hat z}_{\text{寄生项}}
$$

控制器把这个 delta 施加在 **site** 上，所以第二项是纯粹的误差。它只在
$R^{\text{tgt}}=R^{\text{cur}}$ 时为零，也就是姿态已经收敛时；姿态未收敛时它的模长上界是

$$
\big\|\delta(R^{\text{tgt}}-R^{\text{cur}})\hat z\big\| \le 2|\delta|
$$

对 OnRobot RG2（$\delta=12.6$ mm）就是最多 25 mm 的伪位置误差，而且它与姿态误差耦合，
会在整段接近过程中持续存在。回到 site 系作差就完全没有这一项。

相关的两个推论：

- **绝对 action**（`relative=False`）不受影响：`eef_to_site` 之后直接取 `target_pos`，是精确的。
- `action_to_target_pose` 是它的严格逆：先在 site 系里积分出目标，最后再 `site_to_eef`。
- 所有**必须与控制器一致**的量（delta action）或**按 site 调过阈值**的量
  （subtask 终止距离）都必须用 `_get_raw_eef_pose()`，不能用 `get_robot_eef_pose()`。

---

## 7. 这个变换**没有**修正什么

$T_G$ 是沿接近轴的一维平移，只有一个自由度。它不修正：

- **横向偏心** `contact_center_off_axis`：抓取中心偏离工具轴的量。对称爪为 0，但
  Robotiq140 闭合态是 8.37 mm，CalibratedRobotiq140 张开态是 3.03 mm。
- **钳口宽度差异**：`jaw_width` 从 49.4 mm（HandE）到 125.1 mm（Robotiq140）。同一个
  gripper action 在不同爪上对应的开口完全不同，这由 `MG_GRIP_OPEN_CAP` 等
  `mimicgen/utils/grip_physics.py` 里的旋钮单独处理。
- **姿态差异**：`EefTransform` 特意存成完整 4×4 而不是一个标量，就是为了将来能把 per-embodiment
  的姿态修正（例如 `mimicgen/__init__.py` 里 Z1 手腕的 monkeypatch）折进同一个对象，
  但**目前矩阵的旋转块恒为 $I$**。
- **闭合态几何**：$\delta_G$ 只由张开态定义。闭合时 `pad_far` 会变（Robotiq140：2.7 → 16.3 mm），
  这是刻意为之，见 §4。

---

## 8. 在模型侧复用时的注意事项

如果要在策略/模型侧也算 TCP，公式是

$$
p_{\text{tcp}} = p_{\text{eef}} + \delta_G\,R_{\text{site}}[:,2]
$$

对应到 robosuite 的观测键有三个坑：

1. **`robot0_eef_pos` 就是原始 `grip_site`。**
   （`robosuite/robots/robot.py:413`：`return np.array(self.sim.data.site_xpos[self.eef_site_id[arm]])`）
   所以它可以直接当作上式的 $p_{\text{eef}}$。

2. **千万不要用 `robot0_eef_quat` 去转那个 $\hat z$。**
   robosuite ≤ 1.5 的 `eef_quat` 取的是 **hand body** 的四元数，而 `eef_pos` 取的是 site
   ——这是 robosuite 自己在代码注释里承认的不一致
   （[issue #298](https://github.com/ARISE-Initiative/robosuite/issues/298)，为兼容 ≤1.4 的数据集而保留）。
   gripper 根 body 相对法兰带一个常量 quat（Panda 的 `right_gripper` 是
   `quat="0.707107 0 0 -0.707107"`，绕 z 的 −90°），两者差一个 per-gripper 的常量旋转。
   请用 **`robot0_eef_quat_site`**，或直接用 `sim.data.site_xmat[site_id]`。

3. **数据集里已存的 `<camera>_tcp_pixel` 是未对齐的 site 投影。**
   若模型要吃对齐后的 TCP，需要重跑 `render_dataset_views.py`，或用已存在
   `episode.attrs["camera_info"]` 里的内外参把新的 $p_{\text{tcp}}$ 重投影一遍。

每个 gripper 需要记录的参数其实只有三个标量：

| 参数 | 来源 | 说明 |
|---|---|---|
| `delta_G` | `GRIPPER_TCP_OFFSET` | 米，沿 site +z |
| `approach_sign` | `measure()` 输出的 `approach_sign` | 当前 10 个爪全为 +1 |
| `pad_far@open` | `measure()` 输出的 `open.pad_far` | 用于复算与校验 |

另外两个运行时行为要知道：

- `MG_TCP_ALIGN` **默认关闭**（`ENABLE_ENV_VAR`，`"0"` 即关）。关闭时
  `transform_for_gripper` 返回 `IDENTITY_TRANSFORM`。
- `_get_eef_transform` 有缓存，只在 interface 首次构造时读一次环境变量；运行中改
  `MG_TCP_ALIGN` 不生效，必须新建 interface。
- 未注册的 gripper 会直接抛 `KeyError` 而不是退化成 identity——这是刻意的：静默 fallback
  会让新 gripper 恰好以这个模块要修的方式错位，而症状只表现为迁移成功率下降。

---

## 9. 怎么验证

```bash
python -m mimicgen.scripts.measure_gripper_geometry --verify
```

`--verify` 会设 `MG_TCP_ALIGN=1`，然后**通过 datagen 真正调用的 `RobosuiteInterface`
重新测一遍**（`measure(..., in_eef_frame=True)` 用 `interface.get_robot_eef_pose()` 当坐标原点），
断言每个 gripper 张开态的 `pad_far` 都落在 $r_{\text{ref}}=4.4$ mm，容差 $10^{-4}$ m。

这是端到端检查而不是把 §3 的算式重述一遍：它走的是 `transform.py` + 常数表 + interface
这条真实代码路径，常数表过期就会失败。

单元测试见 `tests/test_eef_transform.py`。

### 图形化检查

```bash
python -m mimicgen.scripts.render_tcp_frames --figures --all
```

把 `grip_site` / TCP / 指垫接触面 / eef body 四个点用半透明球标在 gripper 几何上渲染出来，
并为每个 gripper 画一把沿工具轴的毫米尺，把 $r_G-\delta_G=r_{\text{ref}}$ 这条不变量画成两段
等长的色带（本 gripper 一行，Panda 参考一行）。输出到 `outputs/tcp_frames/`，见那里的
README。脚本运行时会逐个打印 `pad_far - delta_G`，常数表过期会直接表现为某一行不是 4.40。

代码：`mimicgen/scripts/render_tcp_frames.py`（CLI）、`mimicgen/render/gripper_markers.py`
（测点 + MuJoCo 渲染）、`mimicgen/render/gripper_figures.py`（matplotlib 排版）。
