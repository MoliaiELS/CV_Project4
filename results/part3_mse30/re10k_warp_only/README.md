# Re10k-1 纯投影补充实验

三种条件共用 7,000 步 DA3-Large-1.1 起点、10 张训练图和 35 张留出图。每轮继续优化 3,000 步，两种投影条件均使用原 `warp_gated` 分支选出的 8 个目标相机和 0.4 的伪观测权重。第二轮各自使用本分支第一轮的检查点生成伪观测。指标基于留出相机的原始 3DGS 渲染，Sim(3) 对齐仅用训练视角拟合。

| 轮次 | 条件 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: |
| 1 | `real_only` | 15.838685 | 0.507848 | 0.113368 |
| 1 | `warp_only` | 15.891303 | 0.511980 | 0.110593 |
| 1 | `warp_gated` | **15.896608** | **0.512370** | **0.110405** |
| 2 | `real_only` | 15.823204 | 0.507116 | 0.113948 |
| 2 | `warp_only` | 15.917125 | 0.513028 | 0.110024 |
| 2 | `warp_gated` | **15.918982** | **0.513214** | **0.109702** |

几何投影将有深度支持的训练图像纹理投到目标视角。相对仅真实图续训，纯投影两轮的 PSNR 分别提高 0.05262 和 0.09392 dB，第二轮 SSIM 提高 0.005911，LPIPS 降低 0.003924。Difix 在两个参考修复结果一致时补充缺少投影覆盖的邻近像素。加入 Difix 后两轮的 PSNR 再提高 0.00530 和 0.00186 dB，第二轮的 SSIM 再提高 0.000186，LPIPS 再降低 0.000322。在该场景、固定视角和单次种子下，几何投影贡献了大部分观测收益。

`warp_only` 在 RTX 4090 上执行，两项原对照取自已有归档。4090 重评 M0 的 PSNR 和 SSIM 与归档相同，LPIPS 的绝对差小于 0.000000002。[完整指标与检查点哈希](re10k_method_comparison.csv) · [原对照](../re10k_closed_loop.csv) · [协议](protocol.json) · [输入收据](replay_receipt.json) · [第一轮逐图指标](round1_metrics.json) · [第二轮逐图指标](round2_metrics.json)

## 4090 上的复现步骤

已部署的工作目录为 `/data/lixin/project4-re10k-warp-only`。在有权限读取该目录的 4090 主机上执行以下命令。`--output` 指定新的结果目录，正式结果目录为 `runs/re10k_da3_warp_only/`。

```bash
cd /data/lixin/project4-re10k-warp-only
bash re10k.sh
bash re10k.sh --run --output "$PWD/runs/re10k_da3_warp_only_replay"
```

训练代码使用干净检出的 `bda7638661ac2af3f36f760e2c3846ce193cd62f`，环境使用 Python 3.10、PyTorch `2.6.0+cu124`、torchvision `0.21.0+cu124`、CUDA 12.4、gsplat `1.5.3` 和 LPIPS `0.1.4`。完整环境列表位于 4090 工作目录的 `environment.freeze.txt`。迁移工作目录时，将本目录中的 [重放脚本](prepare_re10k.py) 和 [环境入口](re10k.sh) 放在根目录，把固定提交检出到 `code/`，将环境放在 `env/`，并复制以下输入及 `weights/torch_cache/` 中的 LPIPS AlexNet 权重。重放入口会核对输入、代码指纹和两轮目标列表。

| 相对于 4090 工作目录的路径 | 用途 |
| --- | --- |
| `inputs/Re10k-1/` | 原始稀疏预处理图像、清单和参考相机 |
| `inputs/original/scene.npz` | DA3-Large 初始化的相机与点云 |
| `inputs/original/step_007000.pt` | 三种条件共用的 M0 |
| `inputs/original/round1-plan.json` | [原 `warp_gated` 第一轮目标清单](round1-plan.json) |
| `inputs/original/round2-plan.json` | [原 `warp_gated` 第二轮目标清单](round2-plan.json) |
| `runs/re10k_da3_warp_only/Re10k-1/warp_only/round1/checkpoint.pt` | 纯投影第一轮检查点 |
| `runs/re10k_da3_warp_only/Re10k-1/warp_only/round2/checkpoint.pt` | 纯投影第二轮检查点 |

三个大型检查点均保留在 4090。重放会记录原目标清单的哈希，并将每轮的训练父模型记录为纯投影分支实际使用的检查点。
