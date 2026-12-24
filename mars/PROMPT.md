# PROMPT.md — hstu-attn-mars 完整提示词

> 结构化操作文档（非技能）：环境检测 → 编译 → 安装 → 运行 Demo → 功能测试。
> README「提示词」节为精简入口，本文件为完整版与约束。
> 约束：真机 GPU 测试一律经锁排队（flock）；禁止触碰非本任务 GPU 进程；
> 测试结束必须确认 GPU Process 段无残留。

## 1. 环境检测

```bash
# Mars HTHPCC 工具链在位
ls /opt/hpcc/bin/htcc && echo "SDK ok"
# GPU 空闲检查（Process 段应为 no process found；避开有外部负载的卡）
ht-smi | tail -14
# 运行时环境（专用 venv + 共享 torch/hcTriton）
export HPCC_PATH=/opt/hpcc
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages
python3 -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.is_available())"
```

关键环境变量（Mars 版 torch 以 `HPCC_PATH` 门控 hpcc 后端——测试脚本已自动
export，手工运行时须显式设置）：

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200   # hcTriton JIT 编译超时
export CUDA_VISIBLE_DEVICES=1                # 测试卡（经锁排队）
```

## 2. 下载源码

```bash
git clone https://github.com/mzyuan-metax/hstu-attn-mars.git
cd hstu-attn-mars
```

## 3. 编译（纯 Python，无设备编译链）

```bash
python3 setup.py bdist_wheel -d dist
# 产物: dist/hstu_attn-1.0+hstu_attn1.0-hpcc3.10.2.6-py3-none-any.whl
```

无 native extension、无 cu-bridge 依赖；hcTriton kernel 运行时 JIT。

## 4. 安装（隔离 venv）

```bash
bash mars/scripts/install_deps.sh [wheelhouse目录]   # 依赖安装（离线感知）
pip install --no-index --no-deps dist/hstu_attn-*.whl
```

## 5. 运行 Demo

```bash
python3 -c "
import torch, hstu_attn
q = torch.randn(64, 4, 64, dtype=torch.float16, device='cuda')
k = torch.randn(64, 4, 64, dtype=torch.float16, device='cuda')
v = torch.randn(64, 4, 64, dtype=torch.float16, device='cuda')
cu = torch.tensor([0, 64], dtype=torch.int32, device='cuda')
out = hstu_attn.hstu_attn_varlen_func(q, k, v, cu, cu, 64, 64, window_size=(-1, 0))
print(out.shape)
"
```

## 6. 功能测试（一键）

```bash
# 全量：CPU 单测 + GPU 双轨 A（vs fp32 参考）+ 双轨 B（vs 厂商 oracle）
flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
# 或分项：
python3 mars/tests/test_reference_cpu.py    # CPU 参考语义（无需 GPU）
python3 mars/tests/test_gpu_track_a.py      # GPU：kernel vs fp32 参考
python3 mars/tests/dump_hstu.py --out /tmp/dump-ours          # 双轨 B：本移植 dump
python3 mars/tests/dump_hstu.py --out /tmp/dump-vendor        # 双轨 B：厂商 oracle dump
python3 mars/tests/compare_dumps.py /tmp/dump-vendor /tmp/dump-ours
```

判过线：fp16 max|diff| ≤ 2e-2、bf16 ≤ 5e-2（vs fp32 参考）；双轨 B 容差
2e-2 abs 或 2e-2 rel。首次运行含 hcTriton JIT 编译（较重，注意
`HTCC_TOOLCHAIN_PROGRAM_TIMEOUT`）。覆盖率清单见 `mars/reports/`。

## 7. 测试后收尾（强制）

```bash
ht-smi | tail -12   # Process 段须为 no process found；按 PID 精确清理残留
```